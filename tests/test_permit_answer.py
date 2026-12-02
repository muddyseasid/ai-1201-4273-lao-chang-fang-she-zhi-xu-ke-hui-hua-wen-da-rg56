import json
from pathlib import Path
from unittest import TestCase

from locationclause.schema import PermitQuestion, PermittedPassage, PermitReview
from locationclause.permit_answer import service
from locationclause.permit_answer import publication as engine


DATA = json.loads((Path(__file__).resolve().parents[1] / 'sample_data' / 'warehouse_location_permits.json').read_text(encoding='utf-8'))
ROWS = DATA['seed']['operations']['permit_answer']
BASE_FACTS = ('location_id', 'shoot_context', 'permit_at')
CLOCK = DATA['demand']['at']


def incoming(at=CLOCK, **shoot_facts):
    request = DATA['demand'] | {'at': at, 'facts': {name: value for name, value in DATA['demand']['facts'].items()
                                                    if name in BASE_FACTS} | shoot_facts}
    return PermitReview(PermitQuestion.parse(request))


def inquiry(limit=5, **shoot_facts):
    request = DATA['demand'] | {'limit': limit,
                                'facts': {name: value for name, value in DATA['demand']['facts'].items()
                                          if name in BASE_FACTS} | shoot_facts}
    return PermitReview(PermitQuestion.parse(request))


def candidate(ref, score, criteria=(), group='north', **facts):
    proof = {field: {'observed': 1, 'units': 'count', 'stage': 'test'} for field in criteria}
    return PermittedPassage(ref, 'available', group, {'criteria': proof} | facts).vote('match', score)


class TestBusinessRules(TestCase):
    def test_reject_duplicate_references(self):
        # TRAP-14: same sheet has two competing updates for a single business key.
        updates = [ROWS[0], ROWS[0]]
        stored, denied = service.apply_patch([], updates, 1)
        self.assertEqual(stored, [])
        self.assertEqual([row['code'] for row in denied], ['duplicate_patch_key'] * 2)

    def test_all_supplied_rows_round_trip(self):
        stored, denied = service.apply_patch([], ROWS, 1)
        self.assertEqual(denied, [])
        self.assertEqual(len(stored), len(ROWS))
        actual = [type(row['ref']) for row in stored]
        self.assertEqual(actual, [str] * len(ROWS))

    def test_tombstone_writes_one_record(self):
        stored, _ = service.apply_patch([], ROWS, 1)
        after, denied = service.apply_patch(stored, [{'ref': ROWS[0]['ref'], 'delete': True}], 2)
        self.assertEqual(denied, [])
        self.assertEqual(len(after), len(stored) - 1)
        self.assertNotIn(ROWS[0]['ref'], {row['ref'] for row in after})


    def test_empty_decision(self):
        # TRAP-43: a result with no entries has an explicit empty business action.
        result = incoming()
        service.evaluate(result, ROWS)
        self.assertEqual(result.permit_citations, [])
        self.assertTrue(result.permit_trace['decision'].endswith('_no_action'))

    def test_output_rejects_below_minimum(self):
        result = incoming()
        result.visible_passages['weak'] = PermittedPassage('weak', 'evidence', 'one', {}).vote('match', -1.)
        service.evaluate(result, ROWS)
        self.assertEqual(result.restricted_hits['below_evidence_floor'], 1)
        self.assertEqual(result.permit_citations, [])

    def test_publication_respects_group_cap(self):
        result = incoming()
        result.visible_passages = {ref: PermittedPassage(ref, 'available', 'north', {}).vote('match', float(score))
                          for score, ref in enumerate(('key-a', 'key-b', 'key-c'), 1)}
        service.evaluate(result, [dict(ROWS[0], group_cap=1)])
        self.assertEqual([row['ref'] for row in result.permit_citations], ['key-c'])
        self.assertEqual(result.restricted_hits['publication_group_limit'], 2)

    def test_low_ranked_unique_evidence_enters_budget_combination(self):
        # TRAP-61: a tight citation budget selects the covering combination, not the ranking cut.
        frame = inquiry(limit=2, min_area_capacity=10, min_escort_count=1)
        frame.visible_passages = {
            'top': candidate('top', 9.0, group='g1'),
            'mid': candidate('mid', 5.0, ('min_area_capacity',), group='g2'),
            'low': candidate('low', 1.0, ('min_escort_count',), group='g3'),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual([row['ref'] for row in frame.permit_citations], ['mid', 'low'])
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_ready')
        items = frame.permit_trace['evidence']['items']
        self.assertEqual(items, {'min_area_capacity': 'cleared', 'min_escort_count': 'cleared'})

    def test_combination_search_finds_full_cover_beyond_greedy(self):
        # TRAP-61: greedy rank order would strand one item; the exact combination clears all.
        items = ('min_area_capacity', 'preferred_outlet_distance', 'max_clause_age',
                 'max_lot_distance', 'min_night_hours', 'min_operator_refs')
        frame = inquiry(limit=2, **{field: 1 for field in items})
        frame.visible_passages = {
            'broad': candidate('broad', 9.0, items[:4], group='g1'),
            'odd': candidate('odd', 8.0, items[:2] + items[4:5], group='g2'),
            'even': candidate('even', 7.0, items[2:4] + items[5:], group='g3'),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual({row['ref'] for row in frame.permit_citations}, {'odd', 'even'})
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_ready')
        self.assertNotIn('clearance_item_unproven', frame.restricted_hits)

    def test_unproven_items_stay_missing_and_force_review(self):
        # TRAP-62: padding the budget with borderline text does not count as evidence.
        frame = inquiry(limit=3, min_area_capacity=10, min_escort_count=1)
        frame.visible_passages = {
            'one': candidate('one', 5.0, ('min_area_capacity',), group='g1'),
            'two': candidate('two', 4.0, group='g2'),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual([row['ref'] for row in frame.permit_citations], ['one', 'two'])
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_review')
        evidence = frame.permit_trace['evidence']
        self.assertEqual(evidence['items']['min_area_capacity'], 'cleared')
        self.assertEqual(evidence['items']['min_escort_count'], 'missing')
        self.assertEqual(evidence['missing'], ['min_escort_count'])
        self.assertEqual(frame.restricted_hits['clearance_item_unproven'], 1)

    def test_prohibition_clause_conflicting_with_clearance_forces_review(self):
        # TRAP-63: a prohibition clause aimed at cleared evidence reverses the verdict.
        frame = inquiry(limit=3, min_escort_count=1)
        frame.visible_passages = {
            'clearance': candidate('clearance', 5.0, ('min_escort_count',), group='g1'),
            'ban': candidate('ban', 4.0, group='g2', prohibits=('security_escort',)),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual([row['ref'] for row in frame.permit_citations], ['clearance'])
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_review')
        conflicts = frame.permit_trace['evidence']['conflicts']
        self.assertEqual(conflicts, [{'ref': 'ban', 'items': ['min_escort_count'], 'metrics': ['security_escort']}])
        self.assertEqual(frame.restricted_hits['prohibition_conflict'], 1)

    def test_prohibition_without_cleared_overlap_does_not_block(self):
        frame = inquiry(limit=3, min_escort_count=1)
        frame.visible_passages = {
            'clearance': candidate('clearance', 5.0, ('min_escort_count',), group='g1'),
            'ban': candidate('ban', 4.0, group='g2', prohibits=('night_hours',)),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_ready')
        self.assertNotIn('conflicts', frame.permit_trace['evidence'])

    def test_prohibition_clause_is_not_dropped_by_score_floor(self):
        frame = inquiry(limit=3, min_escort_count=1)
        frame.visible_passages = {
            'clearance': candidate('clearance', 5.0, ('min_escort_count',), group='g1'),
            'ban': candidate('ban', -3.0, group='g2', prohibits=('security_escort',)),
        }
        service.evaluate(frame, ROWS)
        self.assertEqual(frame.permit_trace['decision'], 'ask-permit_review')
        self.assertNotIn('below_evidence_floor', frame.restricted_hits)
