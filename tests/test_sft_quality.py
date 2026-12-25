"""Deterministic unit tests for the standalone SFT quality module."""
from copy import deepcopy
from itertools import combinations
import json
import unittest
from unittest.mock import patch

from sft_studio import quality
from sft_studio.quality import analyze, duplicate_map, quality_flags, quality_gate, session_metrics


def message(role, content):
    return {'role': role, 'content': content}


def make_session(session_id, messages, **fields):
    result = {'id': session_id, 'messages': messages, 'metadata': {}}
    result.update(fields)
    return result


def dialogue_session(session_id, assistant_text, *, user_text='Please explain this clearly.'):
    return make_session(session_id, [
        message('system', 'A system prompt that must not affect duplicates.'),
        message('user', user_text),
        message('assistant', assistant_text),
    ])


class SessionMetricsTests(unittest.TestCase):
    def test_counts_characters_turns_repetition_and_scripts(self):
        session = make_session('metrics', [
            message('system', 'system text is excluded'),
            message('user', 'Hello  '),
            message('assistant', 'Hello, world!'),
            message('user', '   '),
            message('assistant', ' hello   WORLD '),
            message('assistant', '你好'),
        ])

        self.assertEqual(session_metrics(session), {
            'turns': 3,
            'user_turns': 2,
            'characters': 7 + 13 + 3 + 15 + 2,
            'assistant_characters': 13 + 15 + 2,
            'repeated_assistant_turns': 1,
            'empty_turns': 1,
            'languages': ['han', 'latin'],
        })

    def test_empty_assistant_turns_are_not_repeated_turns(self):
        session = make_session('empty-assistant', [
            message('user', 'Question'),
            message('assistant', ''),
            message('assistant', '   '),
        ])
        metrics = session_metrics(session)
        self.assertEqual(metrics['empty_turns'], 2)
        self.assertEqual(metrics['repeated_assistant_turns'], 0)

    def test_invalid_and_missing_messages_do_not_crash(self):
        for session in (None, {}, {'messages': None}, {'messages': 'bad'}):
            with self.subTest(session=session):
                self.assertEqual(session_metrics(session), {
                    'turns': 0,
                    'user_turns': 0,
                    'characters': 0,
                    'assistant_characters': 0,
                    'repeated_assistant_turns': 0,
                    'empty_turns': 0,
                    'languages': [],
                })

        session = {'messages': [None, message('user', 'valid'), {'role': 'assistant'}]}
        metrics = session_metrics(session)
        self.assertEqual(metrics['user_turns'], 1)
        self.assertEqual(metrics['characters'], 5)
        self.assertEqual(metrics['turns'], 0)

    def test_metrics_do_not_mutate_session(self):
        session = dialogue_session('immutable', 'A deterministic answer.')
        before = deepcopy(session)
        session_metrics(session)
        self.assertEqual(session, before)


class DuplicateMapTests(unittest.TestCase):
    def test_exact_normalized_duplicates_use_smallest_id(self):
        first = dialogue_session('z-session', 'Café au lait!')
        second = dialogue_session('a-session', 'ＣＡＦÉ   AU LAIT')
        second['messages'][0]['content'] = 'Different system text is ignored.'

        mapping = duplicate_map([first, second])
        self.assertEqual(mapping, {'a-session': 'a-session', 'z-session': 'a-session'})
        self.assertEqual(duplicate_map([second, first]), mapping)

    def test_exact_duplicates_are_included_at_threshold_one(self):
        first = dialogue_session('b', 'Exactly the same visible answer.')
        second = dialogue_session('a', 'exactly the same visible answer!')
        self.assertEqual(duplicate_map([first, second], threshold=1.0), {
            'a': 'a', 'b': 'a',
        })

    def test_near_duplicate_with_small_edit(self):
        base = 'The quick brown fox jumps over the lazy dog beside the quiet river.'
        first = dialogue_session('b', base)
        second = dialogue_session('a', base.replace('quiet', 'calm'))

        mapping = duplicate_map([first, second], threshold=0.85)
        self.assertEqual(mapping, {'a': 'a', 'b': 'a'})
        self.assertEqual(duplicate_map([first, second], threshold=0.99), {
            'a': 'a', 'b': 'b',
        })

    def test_unrelated_long_conversations_are_not_duplicates(self):
        first = dialogue_session(
            'first',
            'Astronomers map distant galaxies while carefully measuring stellar spectra.',
        )
        second = dialogue_session(
            'second',
            'A baker kneads dough and prepares fresh bread before the morning customers arrive.',
        )
        self.assertEqual(duplicate_map([first, second]), {
            'first': 'first', 'second': 'second',
        })

    def test_short_and_empty_texts_are_conservative(self):
        sessions = [
            dialogue_session('one', 'hello', user_text='hi'),
            dialogue_session('two', 'hallo', user_text='hi'),
            dialogue_session('three', 'abc', user_text='x'),
            dialogue_session('four', 'abd', user_text='x'),
            make_session('empty-one', []),
            make_session('empty-two', []),
            dialogue_session('punct-one', '!!!', user_text='...'),
            dialogue_session('punct-two', '???', user_text='---'),
        ]
        mapping = duplicate_map(sessions, threshold=0.5)
        self.assertEqual(len(mapping), len(sessions))
        self.assertEqual(len(set(mapping.values())), len(sessions))

    def test_identical_nonempty_short_text_is_still_an_exact_duplicate(self):
        first = dialogue_session('b', 'ok', user_text='hi')
        second = dialogue_session('a', 'OK!', user_text='hi')
        self.assertEqual(duplicate_map([first, second]), {'a': 'a', 'b': 'a'})

    def test_threshold_zero_accepts_all_eligible_near_pairs(self):
        first = dialogue_session(
            'a', 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789')
        second = dialogue_session(
            'b', '鼬疆伽堝 subdued capacitor framework completely different vocabulary')
        self.assertEqual(duplicate_map([first, second], threshold=0.0), {
            'a': 'a', 'b': 'a',
        })
        report = analyze([first, second], threshold=0.0)
        self.assertEqual(len(report['near_duplicate_pairs']), 1)
        self.assertFalse(report['near_duplicate_pairs'][0]['exact'])

    def test_threshold_validation(self):
        invalid = (-0.01, 1.01, float('nan'), float('inf'), float('-inf'), True, '0.8', None)
        sessions = [dialogue_session('a', 'A sufficiently long deterministic answer.')]
        for value in invalid:
            with self.subTest(threshold=value):
                with self.assertRaisesRegex(ValueError, 'threshold'):
                    duplicate_map(sessions, threshold=value)
                with self.assertRaisesRegex(ValueError, 'threshold'):
                    analyze(sessions, threshold=value)
        for value in (0, 0.0, 0.85, 1, 1.0):
            with self.subTest(threshold=value):
                duplicate_map(sessions, threshold=value)
                analyze(sessions, threshold=value)

    def test_invalid_sessions_have_unique_canonical_ids(self):
        sessions = [
            None,
            {},
            {'id': 'bad-messages', 'messages': 'not a list'},
            {'id': 'bad-item', 'messages': [None]},
            {'id': 'bad-content', 'messages': [{'role': 'user', 'content': None}]},
            make_session('empty-one', []),
            make_session('empty-two', []),
        ]
        mapping = duplicate_map(sessions)
        self.assertEqual(len(mapping), len(sessions))
        self.assertEqual(len(set(mapping.values())), len(sessions))
        for session_id in (
            'bad-messages', 'bad-item', 'bad-content', 'empty-one', 'empty-two',
        ):
            self.assertEqual(mapping[session_id], session_id)
        synthetic = [key for key in mapping if key.startswith('__unknown_session_')]
        self.assertEqual(len(synthetic), 2)

    def test_malformed_session_is_not_grouped_by_valid_prefix(self):
        valid = dialogue_session('valid', 'A long answer that should never be grouped with invalid data.')
        invalid = deepcopy(valid)
        invalid['id'] = 'invalid'
        invalid['messages'].append(None)
        self.assertEqual(duplicate_map([valid, invalid]), {
            'invalid': 'invalid', 'valid': 'valid',
        })

    def test_repeated_ids_receive_distinct_synthetic_ids(self):
        first = dialogue_session('same', 'First distinct conversation with enough text.')
        second = dialogue_session('same', 'Second distinct conversation with enough text.')
        mapping = duplicate_map([first, second])
        self.assertEqual(len(mapping), 2)
        self.assertEqual(mapping['same'], 'same')
        synthetic = [key for key in mapping if key != 'same']
        self.assertEqual(len(synthetic), 1)
        self.assertEqual(mapping[synthetic[0]], synthetic[0])

    def test_inverted_index_avoids_all_pairs_at_scale(self):
        sessions = []
        for index in range(120):
            unique = ''.join(
                chr(0x4E00 + ((index * 37 + offset * 11) % 1200))
                for offset in range(36)
            )
            sessions.append(dialogue_session(f'session-{index:03d}', unique))
        with patch('sft_studio.quality._jaccard', wraps=quality._jaccard) as jaccard:
            mapping = duplicate_map(sessions)
        self.assertEqual(len(mapping), len(sessions))
        self.assertLess(jaccard.call_count, len(sessions) * (len(sessions) - 1) // 4)


class QualityFlagsTests(unittest.TestCase):
    def test_structural_and_repetition_flags_are_deterministic(self):
        session = make_session('flags', [
            message('user', 'Question'),
            message('assistant', ''),
            message('assistant', 'Same answer'),
            message('assistant', ' same   ANSWER! '),
        ])
        self.assertEqual(quality_flags(session), [
            'empty_turn', 'repeated_assistant_turn',
        ])
        self.assertEqual(quality_flags(deepcopy(session)), quality_flags(session))

    def test_single_message_and_missing_role_flags(self):
        session = make_session('single', [message('user', 'Only one message.')])
        self.assertEqual(quality_flags(session), [
            'single_message', 'no_assistant_turn',
        ])

    def test_invalid_and_empty_conversation_flags(self):
        self.assertEqual(quality_flags({'id': 'bad', 'messages': 'bad'}), [
            'invalid_messages',
        ])
        self.assertEqual(quality_flags(make_session('empty', [])), [
            'empty_conversation', 'no_assistant_turn', 'no_user_turn',
        ])

    def test_duplicate_flags_use_canonical_id_and_optional_provenance(self):
        session = dialogue_session('current', 'A deterministic answer with enough text.')
        self.assertNotIn('near_duplicate', quality_flags(session))
        self.assertNotIn('near_duplicate', quality_flags(session, 'current'))
        self.assertIn('near_duplicate', quality_flags(session, 'canonical'))
        self.assertEqual(
            quality_flags(session, {'canonical_id': 'current', 'exact': True}),
            ['exact_duplicate'],
        )
        self.assertEqual(
            quality_flags(session, {'canonical_id': 'canonical', 'exact': False}),
            ['near_duplicate'],
        )


class AnalyzeTests(unittest.TestCase):
    def test_aggregate_report_counts_and_statistics(self):
        sessions = [
            make_session(
                's1',
                [
                    message('system', 'ignored'),
                    message('user', 'Hello'),
                    message('assistant', 'answer'),
                    message('user', ''),
                    message('assistant', 'ANSWER!'),
                ],
                status='rejected',
                family_id='family-a',
                scenario_id='scenario-a',
                metadata={
                    'stop_reason': 'natural_end',
                    'validation_errors': [
                        'message 3: empty turn',
                        'no_han_answer',
                        'unknown validation text user@example.com',
                    ],
                    'validation_warnings': ['message 4: repeated assistant turn'],
                    'generator': {'provider': 'provider-a', 'model': 'model-a'},
                    'user_simulator': {'provider': 'provider-a', 'model': 'model-a'},
                },
            ),
            make_session(
                's2',
                [
                    message('user', 'Hi'),
                    message('assistant', 'One'),
                    message('user', 'Next'),
                    message('assistant', 'Two'),
                ],
                status='approved',
                family_id='family-a',
                scenario_id='scenario-b',
                metadata={
                    'stop_reason': 'max_turns',
                    'generator': {'provider': 'provider-a', 'model': 'model-a'},
                    'user_simulator': {'provider': 'provider-b', 'model': 'model-b'},
                },
            ),
            make_session(
                's3',
                [],
                status='failed',
                family_id='family-b',
                scenario_id='scenario-b',
                review_note='configured credential detected; content withheld',
                metadata={
                    'stop_reason': 'failed',
                    'error': 'configured credential detected; content withheld',
                },
            ),
        ]

        report = analyze(sessions)
        self.assertEqual(report['total_sessions'], 3)
        self.assertEqual(report['status_counts'], {
            'approved': 1, 'failed': 1, 'rejected': 1,
        })
        self.assertEqual(report['stop_reasons'], {
            'failed': 1, 'max_turns': 1, 'natural_end': 1,
        })
        self.assertEqual(report['rejection_reasons'], {
            'empty_turn': 1,
            'no_han_answer': 1,
            'other_validation_error': 1,
            'secret_detected': 1,
        })
        self.assertEqual(report['validation_warning_counts'], {
            'repeated_assistant_turn': 1,
        })
        self.assertEqual(report['family_counts'], {'family-a': 2, 'family-b': 1})
        self.assertEqual(report['scenario_counts'], {'scenario-a': 1, 'scenario-b': 2})
        self.assertEqual(report['provider_model_counts'], {
            'provider-a/model-a': 3,
            'provider-b/model-b': 1,
        })
        self.assertEqual(report['turn_stats'], {
            'min': 0, 'max': 2, 'mean': 4 / 3, 'median': 2.0,
        })
        self.assertEqual(report['character_stats'], {
            'min': 0, 'max': 18, 'mean': 10.0, 'median': 12.0,
        })
        self.assertEqual(report['repeated_assistant_turns'], 1)
        self.assertEqual(report['duplicate_groups'], [])
        self.assertEqual(report['near_duplicate_pairs'], [])
        self.assertEqual(report['unique_families'], 2)
        self.assertEqual(report['unique_scenarios'], 2)
        self.assertEqual(report['diversity'], {
            'family_concentration_max_share': 2 / 3,
            'scenario_concentration_max_share': 2 / 3,
        })
        self.assertEqual(report['quality_flags'], {
            'empty_conversation': 1,
            'empty_turn': 1,
            'no_assistant_turn': 1,
            'no_user_turn': 1,
            'repeated_assistant_turn': 1,
        })
        json.dumps(report)

    def test_rejection_reasons_never_include_raw_sensitive_text(self):
        secret = 'sk-test-secret-value'
        session = make_session(
            'sensitive',
            [message('user', 'question')],
            status='failed',
            review_note=f'provider timeout while sending {secret}',
            metadata={
                'error': f'network failure for person@example.com and {secret}',
                'validation_errors': [f'unrecognized failure containing {secret}'],
            },
        )
        report = analyze([session])
        encoded = json.dumps(report, sort_keys=True)
        self.assertNotIn(secret, encoded)
        self.assertNotIn('person@example.com', encoded)
        self.assertEqual(report['rejection_reasons'], {
            'other_validation_error': 1,
            'provider_error': 1,
        })

    def test_note_and_error_categories_are_counted_once_per_category(self):
        session = make_session(
            'failed',
            [],
            status='failed',
            review_note='budget exhausted',
            metadata={'error': 'provider timeout'},
        )
        report = analyze([session])
        self.assertEqual(report['rejection_reasons'], {
            'budget_exhausted': 1,
            'provider_error': 1,
        })

    def test_duplicate_groups_pairs_and_quality_flag_counts(self):
        base = 'A long deterministic conversation about maps stars navigation and the sea.'
        first = dialogue_session('a', base)
        exact = dialogue_session('b', base.upper())
        near = dialogue_session('c', base.replace('sea', 'ocean'))
        unrelated = dialogue_session(
            'd',
            'Completely unrelated material about baking bread and harvesting wheat.',
        )
        report = analyze([near, unrelated, exact, first], threshold=0.85)

        self.assertEqual(report['duplicate_groups'], [['a', 'b', 'c']])
        pairs = report['near_duplicate_pairs']
        self.assertEqual([pair['session_ids'] for pair in pairs], [
            ['a', 'b'], ['a', 'c'], ['b', 'c'],
        ])
        self.assertTrue(pairs[0]['exact'])
        self.assertEqual(pairs[0]['similarity'], 1.0)
        self.assertFalse(pairs[1]['exact'])
        self.assertGreaterEqual(pairs[1]['similarity'], 0.85)
        self.assertEqual(report['quality_flags']['exact_duplicate'], 2)
        self.assertEqual(report['quality_flags']['near_duplicate'], 1)
        json.dumps(report)

    def test_invalid_sessions_and_empty_input_are_json_serializable(self):
        report = analyze([None, {}, {'id': 'bad', 'messages': [None]}])
        self.assertEqual(report['total_sessions'], 3)
        self.assertEqual(report['status_counts'], {'unknown': 3})
        self.assertEqual(report['stop_reasons'], {'unknown': 3})
        self.assertEqual(report['family_counts'], {'unknown': 3})
        self.assertEqual(report['scenario_counts'], {'unknown': 3})
        self.assertEqual(report['unique_families'], 0)
        self.assertEqual(report['unique_scenarios'], 0)
        self.assertEqual(report['quality_flags']['invalid_messages'], 3)
        self.assertNotIn('near_duplicate', report['quality_flags'])
        json.dumps(report)

        empty = analyze([])
        self.assertEqual(empty, {
            'total_sessions': 0,
            'status_counts': {},
            'stop_reasons': {},
            'rejection_reasons': {},
            'validation_warning_counts': {},
            'family_counts': {},
            'scenario_counts': {},
            'provider_model_counts': {},
            'turn_stats': {'min': 0, 'max': 0, 'mean': 0.0, 'median': 0.0},
            'character_stats': {'min': 0, 'max': 0, 'mean': 0.0, 'median': 0.0},
            'repeated_assistant_turns': 0,
            'duplicate_groups': [],
            'near_duplicate_pairs': [],
            'pairs_truncated': False,
            'canonical_by_id': {},
            'exact_canonical_by_id': {},
            'unique_families': 0,
            'unique_scenarios': 0,
            'diversity': {
                'family_concentration_max_share': 0.0,
                'scenario_concentration_max_share': 0.0,
            },
            'quality_flags': {},
        })

    def test_report_is_deterministic_under_input_reordering(self):
        base = 'The deterministic quick brown fox jumps over a lazy dog near the river.'
        sessions = [
            dialogue_session('z', base, user_text='A shared user opening for these sessions.'),
            dialogue_session('a', base.upper(), user_text='A shared user opening for these sessions.'),
            dialogue_session('m', base.replace('river', 'stream'), user_text='A shared user opening for these sessions.'),
            dialogue_session('b', 'An unrelated conversation about databases and distributed systems.'),
        ]
        first = analyze(deepcopy(sessions))
        second = analyze(list(reversed(deepcopy(sessions))))
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )
        self.assertEqual(duplicate_map(sessions), duplicate_map(list(reversed(sessions))))

    def test_analysis_does_not_mutate_sessions(self):
        sessions = [dialogue_session('a', 'A deterministic answer with enough text.')]
        before = deepcopy(sessions)
        analyze(sessions)
        duplicate_map(sessions)
        quality_flags(sessions[0], 'other')
        self.assertEqual(sessions, before)


class QualityGateTests(unittest.TestCase):
    def test_gate_passes_clean_report_and_records_policy(self):
        report = analyze([
            dialogue_session('a', 'A clear answer with sufficient detail.',
                             user_text='Question about maps'),
        ])
        report['family_counts'] = {'maps': 1}
        report['unique_families'] = 1
        result = quality_gate(report)
        self.assertTrue(result['passed'])
        self.assertEqual(result['issues'], [])
        self.assertEqual(result['policy']['max_repeated_assistant_turns'], 0)

    def test_gate_blocks_repetition_concentration_and_structural_flags(self):
        report = {
            'unique_families': 1,
            'diversity': {'family_concentration_max_share': 1.0},
            'repeated_assistant_turns': 2,
            'quality_flags': {'empty_turn': 1, 'near_duplicate': 3},
        }
        result = quality_gate(report, min_families=2, max_family_share=0.5)
        self.assertFalse(result['passed'])
        self.assertTrue(any('unique_families' in issue for issue in result['issues']))
        self.assertTrue(any('family_concentration' in issue for issue in result['issues']))
        self.assertTrue(any('repeated_assistant_turns' in issue for issue in result['issues']))
        self.assertTrue(any('empty_turn' in issue for issue in result['issues']))
        self.assertFalse(any('near_duplicate' in issue for issue in result['issues']))

    def test_gate_validates_policy(self):
        for kwargs in (
            {'min_families': 0}, {'min_families': True}, {'max_family_share': 1.1},
            {'max_family_share': True}, {'max_repeated_assistant_turns': -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                quality_gate({}, **kwargs)


if __name__ == '__main__':
    unittest.main()
