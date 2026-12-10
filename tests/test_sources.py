"""Transitive same-source component tests for receipt closures."""
import unittest

from quarrybench.lineage.contracts import Link
from quarrybench.lineage.sources import (build_source_audit, component_lookup,
                                         eval_source_groups, source_components)


def link(left, right, receipt, relation='variant'):
    return Link.read({'left': left, 'right': right, 'relation': relation, 'receipt': receipt})


def row(key, part):
    from quarrybench.intake.contracts import Row
    return Row(key, part, 0, 1, f'content {key}')


def index(keys_by_part):
    rows = []
    for part, keys in keys_by_part.items():
        rows.extend(row(key, part) for key in keys)
    return {item.key: item for item in rows}


class TestSourceComponents(unittest.TestCase):
    def test_closure_chains_multiple_receipts_into_one_source(self):
        links = (link('a', 'b', 'r1'), link('b', 'c', 'r2'), link('x', 'y', 'r3'))
        sources = source_components(links)
        self.assertEqual(sources, {'source-01': ('a', 'b', 'c'),
                                   'source-02': ('x', 'y')})
        lookup = component_lookup(links)
        self.assertEqual(lookup['a'], lookup['c'])
        self.assertNotEqual(lookup['a'], lookup['x'])

    def test_closure_is_insensitive_to_link_order_and_direction(self):
        forward = (link('a', 'b', 'r1'), link('b', 'c', 'r2'))
        reverse = (link('c', 'b', 'r2'), link('b', 'a', 'r1'))
        self.assertEqual(source_components(forward), source_components(reverse))


class TestSourceAudit(unittest.TestCase):
    def setUp(self):
        # train: t1 t2 ; eval: a b c ; chain a-b-t1 makes a and b affected.
        self.links = (link('t1', 'a', 'r1', 'crop'),
                      link('a', 'b', 'r2', 'translation'))
        self.index = index({'train': ['t1', 't2'], 'eval': ['a', 'b', 'c']})

    def test_transitive_eval_member_is_flagged_without_direct_crossing(self):
        audit = build_source_audit(self.index, self.links)
        self.assertEqual(audit['affected_eval'], ['a', 'b'])
        self.assertEqual(audit['affected_ratio'], '2/3')
        rows = {item['id']: item for item in audit['eval_rows']}
        self.assertTrue(rows['b']['affected'])
        self.assertEqual(rows['b']['train_shared'], ['t1'])
        # c has no receipt and is an independent singleton.
        self.assertFalse(rows['c']['documented'])
        self.assertEqual(rows['c']['source'], 'singleton:c')

    def test_undocumented_samples_remain_independent_eval_sources(self):
        groups = eval_source_groups(self.index, self.links, ('a', 'b', 'c'))
        self.assertEqual([group['source'] for group in groups],
                         ['source-01', 'singleton:c'])
        audit = build_source_audit(self.index, self.links)
        self.assertEqual(audit['independent_eval_sources'], 2)
        self.assertEqual(audit['undocumented_eval'], ['c'])

    def test_explicit_membership_can_clear_a_conflict(self):
        # Dropping t1 from training removes the crossing component.
        audit = build_source_audit(self.index, self.links, train_keys=['t2'])
        self.assertEqual(audit['affected_eval'], [])
        self.assertEqual(audit['affected_ratio'], '0')

    def test_evidence_chain_is_reported_per_component(self):
        audit = build_source_audit(self.index, self.links)
        crossing = [component for component in audit['components'] if component['crossing']]
        self.assertEqual(len(crossing), 1)
        self.assertEqual(crossing[0]['members'], ['a', 'b', 't1'])
        self.assertEqual({item['receipt'] for item in crossing[0]['receipts']}, {'r1', 'r2'})

    def test_unknown_membership_is_rejected(self):
        from quarrybench.archive.contracts import ContractError
        with self.assertRaises(ContractError):
            build_source_audit(self.index, self.links, train_keys=['absent'])
