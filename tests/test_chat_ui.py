"""CPU-only tests for checkpoint chat, optional Gradio wiring and CLI dispatch."""
from contextlib import redirect_stderr
from hashlib import sha256
from importlib.util import find_spec
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training import chat, cli

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "kai"
HAS_TRAINING_DEPS = all(find_spec(name) for name in ("torch", "transformers", "tokenizers"))


class FakeInputs:
    def __init__(self, input_ids):
        import torch

        self.values = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        self.device = None

    def __getitem__(self, key):
        return self.values[key]

    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.messages = None
        self.render_options = None
        self.tokenize_options = None
        self.decoded = None

    def apply_chat_template(self, messages, **options):
        self.messages = messages
        self.render_options = options
        return "rendered prompt"

    def __call__(self, text, **options):
        import torch

        self.text = text
        self.tokenize_options = options
        return FakeInputs(torch.tensor([[10, 11, 12]]))

    def decode(self, tokens, **options):
        self.decoded = (tokens, options)
        return "  hello  "


class FakeModel:
    def __init__(self, context=64, no_cache=True):
        self.config = SimpleNamespace(max_position_embeddings=context)
        self._kai_no_cache = no_cache
        self.generate_options = None

    def generate(self, **options):
        import torch

        self.generate_options = options
        prompt = options["input_ids"].shape[1]
        return torch.tensor([[999] * prompt + [5, self._eos]])

    @property
    def _eos(self):
        return 2


class CheckpointChatTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.device = torch.device("cpu")
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()
        self.session = chat.CheckpointChat(self.model, self.tokenizer, device=self.device,
                                           system_prompt="system", seed=7)

    def test_message_history_and_generation_contract(self):
        history = [{"role": "user", "content": "q1"},
                   {"role": "assistant", "content": "a1"}]
        result = self.session.generate(" q2 ", history, max_new_tokens=4, temperature=0, top_p=.8)
        self.assertEqual(self.tokenizer.messages, [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ])
        self.assertEqual(self.tokenizer.render_options, {
            "tokenize": False, "add_generation_prompt": True, "enable_thinking": False})
        self.assertEqual(self.tokenizer.tokenize_options, {
            "add_special_tokens": False, "return_tensors": "pt"})
        options = self.model.generate_options
        self.assertEqual(options["input_ids"].device, self.device)
        config = options["generation_config"]
        self.assertEqual(config.max_new_tokens, 4)
        self.assertFalse(config.do_sample)
        self.assertIn(config.temperature, (None, 1.0))
        self.assertIn(config.top_p, (None, 1.0))
        self.assertIn(config.top_k, (None, 50))
        self.assertTrue(config.use_cache)
        self.assertEqual(config.eos_token_id, [2, 0])
        self.assertEqual(config.pad_token_id, 0)
        self.assertEqual(config.num_beams, 1)
        self.assertEqual(result.text, "hello")
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.generated_tokens, 2)
        self.assertEqual(result.stop, "eos")
        self.assertEqual(self.tokenizer.decoded, ([5, 2], {"skip_special_tokens": True}))

    def test_legacy_pair_history_and_sampling(self):
        result = self.session.reply("next", [["question", "answer"], [None, None]],
                                    max_new_tokens=2, temperature=.6, top_p=.75)
        self.assertEqual(result, "hello")
        self.assertEqual(self.tokenizer.messages[-3:], [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "next"},
        ])
        config = self.model.generate_options["generation_config"]
        self.assertTrue(config.do_sample)
        self.assertEqual(config.temperature, .6)
        self.assertEqual(config.top_p, .75)

    def test_dense_model_can_use_cache(self):
        session = chat.CheckpointChat(FakeModel(no_cache=False), self.tokenizer, device=self.device)
        session.reply("hello", [], max_new_tokens=1, temperature=0)
        config = session.model.generate_options["generation_config"]
        self.assertTrue(config.use_cache)

    def test_integral_float_limit_from_gradio_slider(self):
        self.session.reply("hello", [], max_new_tokens=2.0, temperature=.5, top_p=.9)
        config = self.model.generate_options["generation_config"]
        self.assertEqual(config.max_new_tokens, 2)
        self.assertIs(type(config.max_new_tokens), int)

    def test_gradio_normalized_text_block_history(self):
        history = [
            {"role": "user", "content": [{"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
        ]
        self.session.reply("q2", history, max_new_tokens=2, temperature=0)
        self.assertEqual(self.tokenizer.messages[-3:], [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ])

    def test_malformed_history_is_rejected(self):
        for history in ([{"role": "tool", "content": "bad"}], [{"role": "user", "content": None}],
                        [{"role": "user", "content": [{"type": "file", "file": {}}]}],
                        [["user only"]], ["not a turn"]):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.session.reply("hello", history)

    def test_context_limit_fails_before_generation(self):
        self.model.config.max_position_embeddings = 4
        with self.assertRaisesRegex(ValueError, "exceeds the model context"):
            self.session.generate("hello", [], max_new_tokens=2, temperature=0)
        self.assertIsNone(self.model.generate_options)

    def test_empty_message_and_invalid_options_are_rejected(self):
        for message, options in ((" ", {}), ("hello", {"max_new_tokens": 0}),
                                 ("hello", {"max_new_tokens": 1.5}),
                                 ("hello", {"temperature": -1}),
                                 ("hello", {"temperature": float("nan")}),
                                 ("hello", {"top_p": 0}), ("hello", {"top_p": 1.1})):
            with self.subTest(message=message, options=options), self.assertRaises(ValueError):
                self.session.generate(message, [], **options)


class ChatCLITests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory(prefix="kai chat tests ")))

    def test_dispatch_forwards_arguments(self):
        argv = ["chat", "--checkpoint", "checkpoint.pt", "--device", "cpu"]
        with patch("training.chat.main", return_value="chatting") as main:
            self.assertEqual(cli.main(argv), "chatting")
        main.assert_called_once_with(argv[1:])

    def test_entrypoint_help_lists_chat_contract(self):
        result = subprocess.run([str(ENTRY), "chat", "--help"], text=True, capture_output=True,
                                env={**os.environ, "HF_HUB_OFFLINE": "1"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for flag in ("--checkpoint", "--device", "--host", "--port", "--share",
                     "--system-prompt", "--max-new-tokens", "--temperature", "--top-p", "--seed", "--no-prefix-cache", "--parallelism"):
            self.assertIn(flag, result.stdout)
        root = subprocess.run([str(ENTRY), "--help"], text=True, capture_output=True,
                              env={**os.environ, "HF_HUB_OFFLINE": "1"})
        self.assertEqual(root.returncode, 0, root.stdout + root.stderr)
        self.assertIn("chat", root.stdout)

    def test_help_does_not_import_heavy_runtime(self):
        script = """
import sys
class BlockHeavy:
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'torch', 'transformers', 'gradio', 'training.full', 'evaluation.sft'}
        if fullname in blocked or any(fullname.startswith(name + '.') for name in blocked):
            raise AssertionError('heavy import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from training.cli import main
main(['chat', '--help'])
"""
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--checkpoint", result.stdout)

    def test_missing_checkpoint_is_an_input_error(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            chat.main(["--checkpoint", str(self.work / "missing.pt")])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Checkpoint does not exist", stderr.getvalue())

    def test_missing_gradio_fails_before_loading_model(self):
        checkpoint = self.work / "checkpoint.pt"
        checkpoint.write_bytes(b"checkpoint")
        with patch.dict(sys.modules, {"gradio": None}), patch("training.chat.load_chat") as load:
            with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
                chat.main(["--checkpoint", str(checkpoint)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("uv pip install -r training/requirements-chat.txt", stderr.getvalue())
        load.assert_not_called()

    def test_invalid_generation_defaults_fail_before_loading(self):
        checkpoint = self.work / "checkpoint.pt"
        checkpoint.write_bytes(b"checkpoint")
        for flags, message in ((["--temperature", "-1"], "temperature"),
                               (["--temperature", "2.1"], "temperature"),
                               (["--top-p", "0"], "top-p"),
                               (["--top-p", "0.01"], "top-p"),
                               (["--max-new-tokens", "0"], "positive integer"),
                               (["--max-new-tokens", "4097"], "1 to 4096"),
                               (["--port", "70000"], "1 to 65535")):
            with self.subTest(flags=flags), patch("training.chat.load_chat") as load:
                with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
                    chat.main(["--checkpoint", str(checkpoint), *flags])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                load.assert_not_called()

    def test_ui_construction_uses_generation_controls(self):
        class Slider:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs

        class Interface:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake = SimpleNamespace(Slider=Slider, ChatInterface=Interface, Request=type("Request", (), {}))
        session = SimpleNamespace(stream_reply=lambda *args, **kwargs: iter(("r", "reply")), checkpoint=Path("run/checkpoint.pt"),
                                  step=7, model_id="tiny", device="cpu")
        with patch("training.chat.gradio_module", return_value=fake):
            interface = chat.build_ui(session, max_new_tokens=32, temperature=.4, top_p=.8)
        import inspect
        fn = interface.kwargs["fn"]
        self.assertTrue(inspect.isgeneratorfunction(fn))
        self.assertIs(fn.__annotations__["request"], fake.Request)
        self.assertEqual(list(fn("hello", [], 32, .4, .8, SimpleNamespace(session_hash="s"))), ["r", "reply"])
        self.assertNotIn("type", interface.kwargs)
        self.assertEqual(interface.kwargs["concurrency_limit"], 1)
        self.assertFalse(interface.kwargs["analytics_enabled"])
        self.assertEqual(interface.kwargs["flagging_mode"], "never")
        self.assertEqual(interface.kwargs["api_visibility"], "private")
        self.assertEqual(len(interface.kwargs["additional_inputs"]), 3)
        self.assertEqual(interface.kwargs["examples"], [["你好，請用臺灣繁體中文簡短介紹自己。", 32, .4, .8]])
        self.assertIn("step 7", interface.kwargs["description"])

    def test_run_launches_local_interface_by_default(self):
        args = chat.build_parser().parse_args(["--checkpoint", "checkpoint.pt"])
        session = SimpleNamespace(checkpoint=Path("checkpoint.pt"), step=1,
                                  model_id="tiny", device="cpu")
        interface = Mock()
        with patch("training.chat.gradio_module"), patch("training.chat.load_chat", return_value=session), \
                patch("training.chat.build_ui", return_value=interface):
            self.assertIs(chat.run(args, checkpoint=Path("checkpoint.pt")), interface)
        interface.launch.assert_called_once_with(server_name="127.0.0.1", server_port=7860,
                                                 share=False)

    def test_load_chat_reuses_checkpoint_reconstruction(self):
        import torch

        checkpoint = self.work / "checkpoint.pt"
        model, tokenizer = FakeModel(), FakeTokenizer()
        state = {"signature": {"model": "tiny", "revision": None, "architecture": {},
                               "method": "full"}, "step": 3, "full": {}}
        with patch("training.evaluate.resolve_checkpoint", return_value=checkpoint) as resolve, \
                patch("training.evaluate.load_checkpoint", return_value=state), \
                patch("training.evaluate.resolve_device", return_value=torch.device("cpu")) as device, \
                patch("training.evaluate.load_evaluation_model", return_value=model) as load, \
                patch("training.qwen.load_tokenizer", return_value=tokenizer) as load_tokenizer:
            session = chat.load_chat("input", "cpu", system_prompt="persona", seed=9)
        resolve.assert_called_once_with("input")
        device.assert_called_once_with("cpu")
        load.assert_called_once_with(state, torch.device("cpu"), dtype="auto", attention_backend="sdpa")
        load_tokenizer.assert_called_once_with("tiny", None)
        self.assertIs(session.model, model)
        self.assertEqual(session.step, 3)
        self.assertEqual(session.system_prompt, "persona")
        self.assertEqual(session.seed, 9)

    def test_load_chat_rejects_a_different_chat_template(self):
        import torch

        state = {"signature": {"model": "tiny", "revision": None, "architecture": {},
                               "method": "full", "template_sha256": "wrong"},
                 "step": 3, "full": {}}
        tokenizer = FakeTokenizer()
        tokenizer.chat_template = "template"
        with patch("training.evaluate.resolve_checkpoint", return_value=Path("checkpoint.pt")), \
                patch("training.evaluate.load_checkpoint", return_value=state), \
                patch("training.evaluate.resolve_device", return_value=torch.device("cpu")), \
                patch("training.evaluate.load_evaluation_model", return_value=FakeModel()) as load, \
                patch("training.qwen.load_tokenizer", return_value=tokenizer):
            with self.assertRaisesRegex(ValueError, "different chat template"):
                chat.load_chat("input", "cpu")
        load.assert_not_called()

    def test_load_chat_rejects_a_replaced_local_snapshot(self):
        snapshot = self.work / "snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        state = {"signature": {"model": str(snapshot), "revision": None, "architecture": {},
                               "method": "full", "snapshots": {"config.json": "wrong"}},
                 "step": 3, "full": {}}
        with patch("training.evaluate.resolve_checkpoint", return_value=Path("checkpoint.pt")), \
                patch("training.evaluate.load_checkpoint", return_value=state), \
                patch("training.evaluate.load_evaluation_model") as load:
            with self.assertRaisesRegex(ValueError, "different local model snapshot"):
                chat.load_chat("input", "cpu")
        load.assert_not_called()


@unittest.skipUnless(HAS_TRAINING_DEPS, "install training dependencies and PyTorch")
class ChatIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from training import qwen
        from training.prepare_sft import file_hash
        from kai_model.architecture_config import architecture_settings
        from .fixtures.qwen import tiny_model

        cls.torch = torch
        offline = patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"})
        offline.start()
        cls.addClassCleanup(offline.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temporary = TemporaryDirectory(prefix="kai chat integration ")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.snapshot = cls.root / "tiny"
        tiny_model(cls.snapshot, layer_types=("full_attention",))
        model = qwen.load_model(str(cls.snapshot), dtype=torch.float32)
        cls.checkpoint = cls.root / "run" / "checkpoint.best.pt"
        cls.checkpoint.parent.mkdir()
        snapshots = {path.name: file_hash(path) for path in cls.snapshot.iterdir()
                     if path.suffix in {".json", ".safetensors", ".jinja"}}
        state = {
            "signature": {"stage": "sft", "method": "full", "model": str(cls.snapshot),
                          "revision": None, "dtype": "torch.float32", "snapshots": snapshots,
                          "architecture": architecture_settings()},
            "step": 7,
            "full": {name: value.detach() for name, value in model.named_parameters()},
            "extra": {},
        }
        cls.torch.save(state, cls.checkpoint)
        del model

    def test_cpu_checkpoint_generation_and_directory_resolution(self):
        before = sha256(self.checkpoint.read_bytes()).hexdigest()
        session = chat.load_chat(self.checkpoint.parent, "cpu", seed=1)
        result = session.generate("hello", [], max_new_tokens=2, temperature=0)
        self.assertIsInstance(result.text, str)
        self.assertGreaterEqual(result.generated_tokens, 1)
        self.assertLessEqual(result.generated_tokens, 2)
        self.assertIn(result.stop, ("eos", "limit"))
        self.assertEqual(session.step, 7)
        self.assertEqual(sha256(self.checkpoint.read_bytes()).hexdigest(), before)

    def test_cpu_auto_parallelism_reports_single_and_dual_rejects(self):
        session = chat.load_chat(self.checkpoint, "cpu", parallelism="auto")
        self.assertEqual(session.parallel_report["selected"], "single")
        self.assertEqual(session.parallel_report["reason"], "two_cuda_gpus_unavailable")
        result = session.generate("hello", [], max_new_tokens=2, temperature=0)
        self.assertGreaterEqual(result.generated_tokens, 1)
        with self.assertRaisesRegex(ValueError, "two visible CUDA GPUs"):
            chat.load_chat(self.checkpoint, "cpu", parallelism="dual")

    def test_checkpoint_only_chat_needs_no_original_weights(self):
        import shutil
        from training import evaluate

        snapshot = self.root / 'metadata-only'
        shutil.copytree(self.snapshot, snapshot, ignore=shutil.ignore_patterns('*.safetensors'))
        state = evaluate.load_checkpoint(self.checkpoint)
        state['signature']['model'] = str(snapshot)
        path = self.root / 'metadata-only.pt'
        self.torch.save(state, path)
        with patch('training.qwen.load_model', side_effect=AssertionError('base weights must not be loaded')):
            session = chat.load_chat(path, 'cpu', seed=1)
        self.assertIs(session.model.lm_head.weight, session.model.model.embed_tokens.weight)
        result = session.generate('hello', [], max_new_tokens=2, temperature=0)
        self.assertGreaterEqual(result.generated_tokens, 1)


if __name__ == "__main__":
    unittest.main()
