"""CPU-only benefit diagnosis fixtures: measured parity is not effectiveness."""
from unittest import TestCase

from training.experiment_report import render
from training.verification import benefits


GIB = 1 << 30


def row(name, speed, peak, *, lane='gpu0', device=0, control=None, verdict=None, reference=None,
        parity=True, **extra):
    r = dict(name=name, status='passed', control=control, lane=lane, cuda_indices=[device],
             precision='off', supervised_tokens=100, effective_tokens=100, world=1,
             tokens_per_second=speed, effective_tokens_per_second=speed,
             measured_peak_bytes=[round(peak * GIB)], step_seconds=[100/speed] * 5,
             first_loss=2., first_grad_norm=1., **extra)
    if reference:
        r['comparison'] = dict(parity=parity, verdict=verdict, loss_abs=0., gradient_rel_l2=1e-6,
                               speed_delta=speed/reference['tokens_per_second']-1,
                               peak_saving=1-r['measured_peak_bytes'][0]/reference['measured_peak_bytes'][0])
    return r


def item_map(report):
    return {i['name']: i for i in benefits.diagnose(report)['items']}


class VerifyBenefitTests(TestCase):
    def test_user_like_report_prioritizes_regressions_not_correctness_passes(self):
        # Deliberately different fixture base rates; findings are calculated
        # from each row's matched control, never from a global fastest arm.
        ce = row('chunked@p1', 125., 5.5, lane='p1', device=0)
        checkpoint = row('chunked@p2', 123., 6.5, lane='p2', device=0)
        no = row('no-recompute', 134., 7.7, lane='p2', device=0, control=checkpoint['name'],
                 reference=checkpoint, verdict='INCONCLUSIVE')
        kernel = row('chunked@p3', 140., 12.2, lane='p3', device=1)
        rows = [
            ce, checkpoint, kernel, no,
            row('standard', 122., 6.5, lane='p1', control=ce['name'], reference=ce, verdict='SIMILAR'),
            row('streamed', 112., 6.55, lane='p1', control=ce['name'], reference=ce, verdict='SLOWER'),
            row('fused', 110., 6.60, lane='p1', control=ce['name'], reference=ce, verdict='SLOWER'),
            row('offload-no-recompute', 127.6, 7.41, lane='p2', control=no['name'],
                reference=no, verdict='SIMILAR'),
            row('offload', 122., 6.47, lane='p2', control=checkpoint['name'],
                reference=checkpoint, verdict='SIMILAR'),
            row('compile-mlp', 136., 12.2, lane='p3', device=1, control=kernel['name'],
                reference=kernel, verdict='SIMILAR', compile=dict(coverage_verified=True, stable=True),
                break_even_updates=None),
            row('torch-gdn', 131., 12.3, lane='p3', device=1, control=kernel['name'],
                reference=kernel, verdict='INCONCLUSIVE'),
            row('liger-ops', 170., 12.0, lane='p3', device=1, control=ce['name'],
                reference=ce, verdict='FASTER'),  # deliberately invalid cross-lane comparison
            dict(name='bucket', lane='p3', status='skipped', reason='identical groups, reusing the control'),
        ]
        checks = [dict(name=r['name'], control=r.get('control') or kernel['name'])
                  for r in rows if r.get('control') or r['name'] == 'bucket']
        report = dict(focus='all', ok=True, runs=rows, checks=checks)
        items = item_map(report)
        self.assertEqual(items['streamed']['category'], 'review')
        self.assertEqual(items['streamed']['correctness'], 'PASSED')
        self.assertEqual(items['fused']['category'], 'review')
        self.assertEqual(items['compile-mlp']['category'], 'no_material_benefit')
        self.assertIn('no new timed graphs', items['compile-mlp']['reason'])
        self.assertEqual(items['offload-no-recompute']['category'], 'tradeoff')
        self.assertIn('Limited', items['offload-no-recompute']['reason'])
        self.assertEqual(items['offload']['category'], 'no_material_benefit')
        self.assertEqual(items['no-recompute']['category'], 'uncertain')
        self.assertEqual(items['native GDN']['category'], 'uncertain')
        self.assertGreater(items['native GDN']['speed_delta'], 0)
        self.assertEqual(items['chunked CE']['category'], 'meets_goal')
        self.assertAlmostEqual(items['chunked CE']['peak_saving'], 1 - 5.5/6.5)
        self.assertLess(items['chunked CE']['observed']['peak_saving'], 0)
        self.assertEqual(items['bucket']['category'], 'unverified')
        self.assertIn('identical groups', items['bucket']['reason'])
        self.assertEqual(items['liger-ops']['category'], 'unverified')
        self.assertIsNone(items['liger-ops']['speed_delta'])
        text = render('verify', [], report)
        self.assertLess(text.index('Optimization benefit diagnosis'), text.index('Measurements'))
        self.assertIn('PRIORITY REVIEW', text)
        self.assertIn('NO MATERIAL BENEFIT', text)

    def test_screen_and_failed_parity_cannot_be_promoted_by_large_deltas(self):
        base = row('chunked', 100., 10.)
        screened = row('fused', 70., 12., control='chunked', reference=base, verdict='SCREEN_SLOWER')
        failed = row('compile-block', 160., 8., control='chunked', reference=base,
                     verdict='MISMATCH', parity=False)
        fast = row('no-recompute', 125., 12., control='chunked', reference=base, verdict='CONFIRMED')
        tiny = row('h2d-prefetch', 100.1, 10.001, control='chunked', reference=base, verdict='SIMILAR')
        result = item_map(dict(focus='all', runs=[base, screened, failed, fast, tiny]))
        self.assertEqual(result['fused']['category'], 'uncertain')
        self.assertEqual(result['fused']['evidence_level'], 'preliminary screen')
        self.assertEqual(result['compile-block']['category'], 'correctness_failure')
        self.assertIsNone(result['compile-block']['speed_delta'])
        self.assertEqual(result['no-recompute']['category'], 'tradeoff')
        self.assertEqual(result['no-recompute']['evidence_level'], 'reverse-pair confirmed')
        self.assertEqual(result['h2d-prefetch']['category'], 'no_material_benefit')

    def test_reused_identical_group_control_is_resolved_but_skip_is_not_a_benefit(self):
        base = row('chunked', 100., 10.)
        alias = dict(name='bfd-padded', status='skipped', lane='gpu0', cuda_indices=[0],
                     reason='identical groups, reusing the control')
        packed = row('padding-free-matched', 120., 9., control='bfd-padded',
                     reference=base, verdict='FASTER')
        report = dict(focus='all', runs=[base, alias, packed], checks=[
            dict(name='bfd-padded', control='chunked'),
            dict(name='padding-free-matched', control='bfd-padded')])
        items = item_map(report)
        self.assertEqual(items['bfd-padded']['category'], 'unverified')
        self.assertEqual(items['padding-free-matched']['category'], 'meets_goal')
        self.assertEqual(items['padding-free-matched']['control'], 'chunked')
        self.assertEqual(items['padding-free-matched']['requested_control'], 'bfd-padded')

    def test_public_cli_json_and_notebook_share_findings_without_extra_workers(self):
        from .test_verify_defaults import VerificationDefaultTests

        report, calls = VerificationDefaultTests().invoke(['--dense', '--checks', 'ce', 'checkpoint'])
        findings = report['benefit_diagnostics']
        self.assertTrue(findings['items'])
        self.assertIn('scope', findings)
        self.assertEqual({i['observed']['trial'] for i in findings['items']},
                         {check['name'] for check in report['checks']})
        self.assertEqual(len(calls), sum(r['status'] == 'passed' for r in report['runs']))
        text = render('verify', [], report)
        self.assertLess(text.index('Optimization benefit diagnosis'), text.index('Measurements'))

    def test_combo_goal_and_fp8_remain_separate_from_model_quality(self):
        on = row('combined', 120., 11.)
        off = row('without-checkpoint', 100., 10.)
        effects = [dict(feature='checkpoint', enabled=on['name'], control=off['name'],
                        verdict='FASTER', parity=True, speed_delta=.20, peak_saving=-.10)]
        result = item_map(dict(focus='combo', runs=[on, off], effects=effects))
        self.assertEqual(result['checkpoint']['category'], 'tradeoff')
        bf16, fp8 = row('bf16', 100., 10.), row('float8', 130., 8.)
        cost = dict(verdict='FASTER', speed_delta=.3, peak_saving=.2)
        item = item_map(dict(focus='float8', runs=[bf16, fp8], cost_comparison=cost))['float8']
        self.assertEqual(item['category'], 'meets_goal')
        self.assertEqual(item['correctness'], 'drift only')
        self.assertIn('training quality', item['reason'])
