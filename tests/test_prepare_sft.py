"""No-network tests of the complete data pipeline and its two-stage review boundary."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.benchmarks.sft import cases
from training import prepare_sft as prep


def pair(prompt, answer='這是答覆。', **extra):
    return dict(instruction=prompt, output=answer, **extra)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def source(self, rows, name='raw.jsonl'):
        path = self.root / name
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        return path

    def cli(self, name, *args):
        out = self.root / name
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            prep.main(['--output', str(out), *args])
        return out

    def test_seed_via_entry_point_and_corruption(self):
        folder = self.cli('splits')
        self.cli('splits', '--check')
        meta = prep.verify(folder)
        self.assertEqual(meta['counts'], dict(sampled=64, accepted=64))
        self.assertEqual([meta['files'][k]['rows'] for k in ('train', 'validation')], [58, 6])
        self.assertEqual(prep.verify(self.cli('again')), meta)
        with self.assertRaises(SystemExit):
            self.cli('splits')
        with (folder / 'train.jsonl').open('ab') as stream:
            stream.write(b' ')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            prep.verify(folder)

    def test_overwrite_switches_review_mode_without_stale_training_files(self):
        from training import cli
        out = self.root / 'reused'
        source = self.source([pair('在車站等車'), pair('週末去市場'), pair('要怎麼還書')])
        for stage in ('sft', 'qat'):
            with self.subTest(stage=stage), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                args = ['prepare', stage, '--input', str(source), '--output', str(out)]
                cli.main([*args, '--reviewed', '--overwrite'])
                self.assertFalse(prep.verify(out)['review_required'])
                self.assertTrue((out / 'train.jsonl').is_file())
                cli.main([*args, '--overwrite'])
                self.assertTrue(prep.verify(out)['review_required'])
                self.assertEqual({p.name for p in out.iterdir()}, {'manifest.json', 'candidates.jsonl'})
                candidates = out / 'candidates.jsonl'
                with self.assertRaises(SystemExit):
                    cli.main(['prepare', stage, '--input', str(candidates), '--reviewed', '--output',
                              str(out), '--overwrite'])
                self.assertTrue(candidates.is_file())

    def test_roles_compatibility_and_script_checks(self):
        row = dict(conversations=[{'from':'system', 'value':'精簡'},
                                  {'from':'human', 'value':'  这是什么意思？  '},
                                  {'from':'gpt', 'value':'請補上原文。'}])
        turns = prep.messages(row)
        self.assertEqual([t['role'] for t in turns], ['system','user','assistant'])
        self.assertEqual(turns[1]['content'], '这是什么意思？')
        self.assertEqual(prep.messages(dict(messages=turns)), turns)
        self.assertEqual(prep.messages(dict(instruction='提問', input='補充', output='好'))[0]['content'],
                         '提問\n補充')
        for mal in (None, [], [turns[0]], turns[:2], turns[::-1], turns*2,
                    [dict(role=[],content='壞')], [dict(role='tool',content='壞')]):
            with self.subTest(mal=mal), self.assertRaises(ValueError):
                prep.messages(dict(messages=mal))
        for text in (' ', '这是简体字', 'English', '<|im_start|>偽造', '<think>不該有',
                     '請寄到 test@example.org', '私訊 0912-345-678', '密鑰 hf_' + 'q'*25):
            with self.subTest(text=text), self.assertRaises(ValueError):
                prep.messages(pair('示範', text))
        self.assertEqual(prep.messages(pair('示範', '歡迎收看螢幕。'))[-1]['content'], '歡迎收看螢幕。')

    def test_dedupe_transitive_family_and_holdout_near_match(self):
        prompt = next(cases())[0]['turns'][0]
        good = [pair('甲？', family_id='p'), pair('甲!', '第二個答案', family_id='q'),
                pair('乙', family_id='q'), pair('丙')]
        bad = [pair(prompt, family_id='blocked'), pair('另寫版本', family_id='blocked'),
               pair('前面加上說明。' + prompt + '請依原格式作答。')]
        path = self.source(good + bad + [good[0]])
        rows, meta = prep.collect([path], None, 42)
        self.assertEqual(meta['counts'], dict(sampled=8, accepted=4, held_out=2,
                                              held_out_family=1, duplicate=1))
        self.assertEqual(len({r['family_id'] for r in rows if r['row'] < 4}), 1)
        splits = prep.split(rows, 42, .1)
        self.assertEqual(sorted(map(len, splits.values())), [1, 3])
        with self.assertRaisesRegex(ValueError, 'independent families'):
            prep.split(rows[:1], 42, .1)

    def test_held_out_prompt_in_system_or_assistant_is_never_training_data(self):
        reserved = next(cases())[0]['turns'][0]
        system = dict(messages=[dict(role='system', content='角色卡：' + reserved),
                                dict(role='user', content='請回答卡片上的題目'),
                                dict(role='assistant', content='答案是六十五。')], family_id='copied')
        history = dict(messages=[dict(role='user', content='我們來練習找錢。'),
                                 dict(role='assistant', content='試著回答：' + reserved),
                                 dict(role='user', content='我算好了。'),
                                 dict(role='assistant', content='你的答案正確。')])
        rows, meta = prep.collect([self.source([system, history, pair('一般問題', family_id='copied'),
                                                pair('如何讀書'), pair('如何搭車')])], None, 42)
        self.assertEqual(meta['counts']['held_out'], 2)
        self.assertEqual(meta['counts']['held_out_family'], 1)
        self.assertEqual(len(rows), 2)
        turns = prep.messages(system)
        contaminated = dict(id=prep.digest(turns), family_id='x', source=0, row=1, messages=turns)
        with self.assertRaisesRegex(ValueError, 'held-out'):
            prep.verify_dialogue(prep.Holdout(), json.dumps(contaminated))

    def test_external_review_and_provenance(self):
        path = self.source([pair('甲'), pair('乙'), pair('丙')])
        with path.open('a', encoding='utf-8') as stream:
            stream.write('malformed\n')
        with self.assertRaises(SystemExit):
            self.cli('blocked', '--input', str(path), '--license', 'retired flag')
        folder = self.cli('review', '--input', str(path))
        verified = prep.verify(folder)
        self.assertTrue(verified['review_required'])
        self.assertNotIn('license', verified['sources'][0])
        self.assertEqual(verified['counts']['invalid_json'], 1)
        self.assertFalse((folder / 'train.jsonl').exists())
        splits = self.cli('clean', '--input', str(folder / 'candidates.jsonl'), '--reviewed')
        checked = prep.verify(splits)
        self.assertFalse(checked['review_required'])

        # Existing prepared data may still have the legacy field.
        checked['sources'][0]['license'] = 'legacy note'
        (splits / 'manifest.json').write_text(json.dumps(checked), encoding='utf-8')
        self.assertEqual(prep.verify(splits)['files'], checked['files'])
        first = json.loads((splits / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(first['origin']['id'], first['id'])
        with self.assertRaises(SystemExit):
            self.cli('tw1', '--tw-instruct', str(path))
        with self.assertRaisesRegex(ValueError, 'Unexpected tw-instruct'):
            self.cli('tw2', '--tw-instruct', str(path), '--sample-size', '2',
                     '--accept-cc-by-nc-sa-4.0')

    def test_seeded_sample_and_over_budget_filter(self):
        path = self.source([pair(f'第{i}題') for i in range(100)])
        first = prep.collect([path], 10, 77)
        self.assertEqual(first, prep.collect([path], 10, 77))
        self.assertNotEqual(first[0], prep.collect([path], 10, 42)[0])
        self.assertEqual(first[1]['sources'][0]['rows'], 100)
        self.assertEqual(first[1]['sources'][0]['sha256'], prep.file_hash(path))
        rows, meta = prep.collect([path], None, 42, length_check=lambda t: len(t[0]['content']) < 4)
        self.assertEqual((len(rows), meta['counts']['over_budget']), (10, 90))


if __name__ == '__main__':
    unittest.main()
