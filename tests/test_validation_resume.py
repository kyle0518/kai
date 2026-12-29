"""Focused tests for validation scheduler resume and best-checkpoint copying."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.validation.config import DatasetSpec, SelectionConfig, ValidationConfig
from training.validation.datasets import ValidationDataset
from training.validation.engine import ValidationEngine
from training.validation.metrics import SCORING_VERSION, DatasetResult, Metrics, ValidationResult
from training.validation.scheduler import AdaptiveValidationScheduler


def tiny_dataset(name="target", lengths=(1, 2, 3), *, role="target"):
    rows = [SimpleNamespace(prompt=[index + 10], target=[1] * length,
                            length=1 + length) for index, length in enumerate(lengths)]
    return ValidationDataset(name, rows, kind="cpt", source_fingerprint=f"source-{name}", role=role)


def validation_config(**overrides):
    values = dict(datasets=(DatasetSpec("target", Path("unused.jsonl"), role="target"),),
                  selection=None)
    values.update(overrides)
    return ValidationConfig(**values)


def validation_result(*, level="full", step=3, loss=1.5):
    dataset = DatasetResult(
        name="target", role="target", level=level, step=step, tokens_seen=step * 10,
        fingerprint="fingerprint", source_fingerprint="source", selection_digest="selection",
        scoring_version=SCORING_VERSION,
        metrics=Metrics(loss_sum=loss * 4, valid_tokens=4, examples=3, seconds=.5),
    )
    return ValidationResult(level=level, step=step, tokens_seen=step * 10,
                            datasets={"target": dataset}, seconds=.5, complete=True)


def saved_scheduler_state(config, datasets):
    engine = ValidationEngine(config, datasets)
    scheduler = AdaptiveValidationScheduler.from_config(config, quick_steps=25, full_steps=50)
    scheduler.observe_update(2.0, 100)
    scheduler.observe_validation("quick", .5, 10)
    scheduler.observe_validation("full", 1.0, 20)
    scheduler.mark("quick", step=4, tokens_seen=400)
    scheduler.mark("full", step=2, tokens_seen=200)
    scheduler.urgency = 1.25
    engine.scheduler = scheduler
    return json.loads(json.dumps(engine.state_dict())), scheduler.to_dict()


class ValidationResumeTests(unittest.TestCase):
    def setUp(self):
        self.config = validation_config(selection=SelectionConfig("target"))
        self.datasets = {"target": tiny_dataset()}

    def test_saved_scheduler_is_restored_when_eval_every_is_omitted(self):
        state, expected = saved_scheduler_state(self.config, self.datasets)

        restored = ValidationEngine(self.config, self.datasets, state=state,
                                    quick_steps=None, full_steps=None, schedule_explicit=False)

        self.assertEqual(restored.scheduler.to_dict(), expected)
        self.assertEqual(restored.scheduler.explicit_quick_steps, 25)
        self.assertEqual(restored.scheduler.explicit_full_steps, 50)
        self.assertEqual(restored.scheduler.last_quick_tokens, 400)
        self.assertEqual(restored.scheduler.last_full_tokens, 200)
        self.assertEqual(restored.scheduler.update_seconds_ema, 2.0)

    def test_explicit_quick_full_and_auto_overrides_are_applied(self):
        state, expected = saved_scheduler_state(self.config, self.datasets)
        cases = (
            (7, 11, 7, 11),
            (9, None, 9, None),
            (None, None, None, None),
            (None, 0, None, 0),
        )
        for quick_steps, full_steps, expected_quick, expected_full in cases:
            with self.subTest(quick_steps=quick_steps, full_steps=full_steps):
                restored = ValidationEngine(self.config, self.datasets, state=state,
                                            quick_steps=quick_steps, full_steps=full_steps,
                                            schedule_explicit=True)

                self.assertEqual(restored.scheduler.explicit_quick_steps, expected_quick)
                self.assertEqual(restored.scheduler.explicit_full_steps, expected_full)
                self.assertEqual(restored.scheduler.last_quick_tokens,
                                 expected["last_quick_tokens"])
                self.assertEqual(restored.scheduler.update_tokens_ema,
                                 expected["update_tokens_ema"])
                if full_steps == 0:
                    restored.advance(100000)
                    self.assertFalse(restored.due("full", step=1000))

    def test_validation_compatibility_pins_match_current_sources(self):
        from training import prepare_sft
        from training.data_cache_compat import (
            MULTI_DATASET_VALIDATION, ENGINE_SPLIT, PRE_EXECUTION, NWAY_MP, FSDP_POLICIES, LASTKV_OFF, CPT_EXECUTION, CHECKPOINT_CONSISTENCY)

        root = Path(__file__).resolve().parents[1]
        for name, (_, current) in MULTI_DATASET_VALIDATION.items():
            with self.subTest(source=name):
                if name in PRE_EXECUTION:
                    self.assertEqual(current, PRE_EXECUTION[name])
                    current = ENGINE_SPLIT[name]
                for changes in (NWAY_MP, FSDP_POLICIES, LASTKV_OFF, CPT_EXECUTION, CHECKPOINT_CONSISTENCY):
                    if name in changes:
                        self.assertEqual(current, changes[name][0])
                        current = changes[name][1]
                path = root / ("kai_model" if name == "projection.py" else "training") / name
                self.assertEqual(prepare_sft.file_hash(path), current)

    def test_recorded_validation_bridges_only_signature_integration(self):
        from training import data_cache_compat as compat, prepare_sft, train

        root = Path(__file__).resolve().parents[1]
        validation_hashes = train.validation_source_hashes()
        base_sources = {
            'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[1],
            'validation/config.py': validation_hashes['validation/config.py'],
            'validation/executor.py': validation_hashes['validation/executor.py'],
        }
        base = dict(stage='sft', validation={'config': {'padding_free': False}},
                    source_sha256=base_sources)
        previous = dict(base, source_sha256={
            **base_sources, 'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[0]})
        self.assertTrue(compat.pre_cpt_tokens_match(previous, base))

        packing_sources = {
            **base_sources,
            'variable.py': prepare_sft.file_hash(root / 'training/variable.py'),
            'token_batching.py': compat.LENGTH_BUCKETS['token_batching.py'][0],  # pre-engine checkpoint
            'plan_storage.py': prepare_sft.file_hash(root / 'training/plan_storage.py'),
            'varlen.py': prepare_sft.file_hash(root / 'kai_model/varlen.py'),
        }
        packed = dict(base, validation={'config': {'padding_free': True}},
                      batching={'mode': 'packed'}, packed_execution={'supported': True},
                      source_sha256=packing_sources)
        old_packing = {
            **packing_sources,
            'train.py': compat.TRAINER_SIGNATURE_INTEGRATION[0],
            **{name: pair[0] for name, pair in compat.SCALABLE_PACKING.items()},
        }
        old_packing.pop('plan_storage.py')
        self.assertTrue(compat.pre_cpt_tokens_match(
            dict(packed, source_sha256=old_packing), packed))

        # main@5a026ab already had scalable packing but not the new source pin.
        main_packing = dict(old_packing)
        main_packing.update({name: pair[1] for name, pair in compat.SCALABLE_PACKING.items()})
        self.assertTrue(compat.pre_cpt_tokens_match(
            dict(packed, source_sha256=main_packing), packed))

        validation_only = dict(packed)
        validation_only.pop('batching')
        validation_only_current_sources = dict(packing_sources)
        validation_only_current_sources.pop('token_batching.py')
        validation_only['source_sha256'] = validation_only_current_sources
        validation_only_sources = dict(main_packing)
        validation_only_sources.pop('token_batching.py')
        self.assertTrue(compat.pre_cpt_tokens_match(
            dict(validation_only, source_sha256=validation_only_sources), validation_only))

        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(previous, validation={'config': {'padding_free': True}}), base))
        self.assertFalse(compat.pre_cpt_tokens_match(previous, dict(base, source_sha256={
            **base_sources, 'validation/executor.py': 'unreviewed'})))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(packed, source_sha256={**main_packing, 'plan_storage.py': 'unreviewed'}), packed))
        deleted_packed = dict(packed, source_sha256={
            name: digest for name, digest in packing_sources.items() if name != 'plan_storage.py'})
        self.assertIsNone(compat.before_trainer_signature_integration(
            deleted_packed, dict(packed, source_sha256=main_packing)))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(packed, source_sha256=main_packing), deleted_packed))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(validation_only, source_sha256=validation_only_sources),
            dict(validation_only, source_sha256={**validation_only['source_sha256'],
                                                 'plan_storage.py': '0' * 64})))
        deleted_validation = dict(validation_only, source_sha256={
            name: digest for name, digest in validation_only_current_sources.items()
            if name != 'plan_storage.py'})
        self.assertIsNone(compat.before_trainer_signature_integration(
            deleted_validation, dict(validation_only, source_sha256=validation_only_sources)))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(validation_only, source_sha256=validation_only_sources), deleted_validation))
        self.assertFalse(compat.pre_cpt_tokens_match(
            dict(packed, source_sha256=old_packing), dict(packed, source_sha256={
                **packing_sources, 'variable.py': 'unreviewed'})))

    def test_effective_eval_every_reports_zero_for_disabled_validation(self):
        from training import train

        disabled = AdaptiveValidationScheduler(explicit_quick_steps=0, explicit_full_steps=0)
        self.assertEqual(train.effective_validation_eval_every(disabled), 0)
        fixed = AdaptiveValidationScheduler(explicit_quick_steps=7, explicit_full_steps=11)
        self.assertEqual(train.effective_validation_eval_every(fixed), 7)
        self.assertEqual(train.effective_validation_eval_every(AdaptiveValidationScheduler()), "auto")

    def test_rank_error_synchronization_propagates_owner_failures(self):
        from training import train

        group = SimpleNamespace(size=2)
        error = OSError("disk full")

        def gather(outputs, message):
            outputs[0] = "OSError: disk full"
            outputs[1] = None

        with patch("torch.distributed.all_gather_object", side_effect=gather):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                train._synchronize_rank_error(group, "cpu", None)
        with self.assertRaisesRegex(OSError, "disk full"):
            train._synchronize_rank_error(None, "cpu", error)

    def test_validation_source_hashes_are_namespaced(self):
        from training import train

        hashes = train.validation_source_hashes()
        self.assertIn("validation/distributed.py", hashes)
        self.assertIn("validation/engine.py", hashes)
        self.assertNotIn("distributed.py", hashes)
        self.assertTrue(all(len(value) == 64 for value in hashes.values()))

    def test_invalid_best_checkpoint_state_is_rejected(self):
        config = validation_config(selection=SelectionConfig("target"))
        engine = ValidationEngine(config, self.datasets)
        result = validation_result()
        engine.commit_best(result, 1.5)
        valid = engine.state_dict()
        cases = (
            ("best_score", "1.5"), ("best_score", True), ("best_score", 2.0),
            ("best_step", "3"), ("best_step", 4), ("best_result", None),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                state = json.loads(json.dumps(valid))
                state[key] = value
                with self.assertRaises(ValueError):
                    ValidationEngine(config, self.datasets, state=state)
        state = json.loads(json.dumps(valid))
        state["scheduler"]["urgency"] = -4
        with self.assertRaisesRegex(ValueError, "urgency"):
            ValidationEngine(config, self.datasets, state=state)

    def test_engine_state_round_trips_through_json(self):
        engine = ValidationEngine(self.config, self.datasets)
        engine.advance(123)
        engine.scheduler = AdaptiveValidationScheduler.from_config(self.config, quick_steps=10)
        engine.scheduler.observe_update(2.0, 100)
        engine.scheduler.observe_validation("quick", .5, 10)
        engine.scheduler.mark("quick", step=3, tokens_seen=123)
        engine.scheduler.urgency = 1.25
        result = validation_result()
        engine.history.append(result)
        engine.baselines["full"] = result
        engine.commit_best(result, 1.5)
        engine.record_benchmark("capability", {"score": .75})
        state = json.loads(json.dumps(engine.state_dict()))

        restored = ValidationEngine(self.config, self.datasets, state=state)

        self.assertEqual(restored.state_dict(), state)
        self.assertEqual(restored.scheduler.to_dict(), engine.scheduler.to_dict())
        self.assertEqual(restored.history, [result])
        self.assertEqual(restored.baselines["full"], result)
        self.assertEqual(restored.best_result, result)
        self.assertEqual((restored.best_score, restored.best_step), (1.5, 3))
        self.assertEqual(restored.benchmarks, {"capability": {"score": .75}})
        self.assertEqual(restored.tokens_seen, 123)


class BestCheckpointCopyTests(unittest.TestCase):
    def setUp(self):
        from training.engine import checkpoints as train

        self.train = train
        self.temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(self.temporary)
        self.source = self.root / "source" / "checkpoint.best.pt"
        self.destination = self.root / "destination" / "checkpoint.best.pt"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"new checkpoint bytes")
        self.source_metadata = train.best_metadata_path(self.source)
        self.destination_metadata = train.best_metadata_path(self.destination)
        self.source_metadata.write_text(json.dumps(self.metadata(b"new checkpoint bytes", 2)),
                                        encoding="utf-8")

    def metadata(self, payload, step):
        return {"format": self.train.BEST_CHECKPOINT_FORMAT, "step": step, "loss": 1.0,
                "score": 1.0, "bytes": len(payload), "phase": "train",
                "sha256": sha256(payload).hexdigest()}

    def test_copies_checkpoint_and_metadata_with_atomic_file_helper(self):
        with patch.object(self.train, "_atomic_copy", wraps=self.train._atomic_copy) as atomic_copy:
            self.train._copy_best_checkpoint(self.source, self.destination)

        self.assertEqual(self.destination.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.destination_metadata.read_bytes(), self.source_metadata.read_bytes())
        copies = [(Path(call.args[0]), Path(call.args[1])) for call in atomic_copy.call_args_list]
        self.assertIn((self.source, self.destination), copies)
        self.assertIn((self.source_metadata, self.destination_metadata), copies)
        self.assertEqual(sorted(path.name for path in self.destination.parent.iterdir()),
                         ["checkpoint.best.json", "checkpoint.best.pt"])

    def test_metadata_copy_failure_restores_previous_pair(self):
        old_checkpoint = b"old checkpoint bytes"
        old_metadata = self.metadata(old_checkpoint, 1)
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(old_checkpoint)
        self.destination_metadata.write_text(json.dumps(old_metadata), encoding="utf-8")
        real_copy = self.train._atomic_copy

        def fail_metadata(source, destination):
            if Path(source) == self.source_metadata:
                raise OSError("metadata copy failed")
            return real_copy(source, destination)

        with patch.object(self.train, "_atomic_copy", side_effect=fail_metadata):
            with self.assertRaisesRegex(OSError, "metadata copy failed"):
                self.train._copy_best_checkpoint(self.source, self.destination)

        self.assertEqual(self.destination.read_bytes(), old_checkpoint)
        self.assertEqual(json.loads(self.destination_metadata.read_text(encoding="utf-8")), old_metadata)
        self.assertEqual(sorted(path.name for path in self.destination.parent.iterdir()),
                         ["checkpoint.best.json", "checkpoint.best.pt"])

    def test_metadata_copy_failure_removes_new_unpaired_checkpoint(self):
        real_copy = self.train._atomic_copy

        def fail_metadata(source, destination):
            if Path(source) == self.source_metadata:
                raise OSError("metadata copy failed")
            return real_copy(source, destination)

        with patch.object(self.train, "_atomic_copy", side_effect=fail_metadata):
            with self.assertRaisesRegex(OSError, "metadata copy failed"):
                self.train._copy_best_checkpoint(self.source, self.destination)

        self.assertFalse(self.destination.exists())
        self.assertFalse(self.destination_metadata.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
