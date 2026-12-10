from dataclasses import replace

from quarrybench.archive.contracts import ContractError
from quarrybench.loader.packing import verify_stream
from quarrybench.loader.service import compare_widths, dataset_view, label_counts, read_batches, slot_totals, trace
from _corpus import Corpus


class TestLoader(Corpus):
    def view(self, part='eval'):
        return dataset_view(self.archive, self.manifest, part)

    def test_active_membership_stable_across_widths(self):
        view = self.view()
        for width in (1, 2, 5, 6, 9):
            keys = [slot.row.key for frame in read_batches(view, width) for slot in frame.present()]
            self.assertEqual(keys, list(self.manifest.evaluation))

    def test_partial_blocks_retain_the_active_mask(self):
        first, tail = read_batches(self.view(), 5)
        self.assertTrue(all(slot.active for slot in first.slots))
        self.assertEqual([slot.active for slot in tail.slots], [True,False,False,False,False])
        self.assertEqual({slot.row.key for slot in tail.slots}, {'f'})
        self.assertEqual(slot_totals(self.view(), 5), {'active':6, 'padding':4})

    def test_bad_widths(self):
        for width in (0, -1, 4097, True):
            with self.subTest(width=width), self.assertRaises(ContractError):
                list(read_batches(self.view(), width))

    def test_trace_paging_keeps_full_totals(self):
        report = trace(self.archive, self.manifest, 'eval', 2, start=2, limit=1)
        self.assertEqual(report['active'], 6)
        self.assertEqual(report['padding'], 0)
        self.assertEqual(report['batches'], 3)
        self.assertEqual([frame['index'] for frame in report['frames']], [2])

    def test_empty_tail_does_not_create_padding_frame(self):
        plan = compare_widths(self.archive, self.manifest, 'eval', [3, 5, 6])['options']
        self.assertEqual([(item['batches'], item['padding']) for item in plan], [(2,0),(2,4),(1,0)])
        self.assertEqual(label_counts(self.view('train'), 5), {0:1,1:3})

    def test_stream_checks_truncation_and_order(self):
        view = self.view()
        first, second = read_batches(view, 3)
        with self.assertRaisesRegex(ContractError, 'ended'):
            list(verify_stream(view, [first], 3))
        with self.assertRaisesRegex(ContractError, 'membership'):
            list(verify_stream(view, [replace(second, index=0)], 3))

    def test_unresolved_or_repeated_view_members_are_rejected(self):
        view = self.view()
        for keys, message in (((), 'at least one'), (('a','a'), 'repeats row'),
                              (('a','nonexistent'), 'has no row'), (('t1',), 'has no row')):
            with self.subTest(keys=keys), self.assertRaisesRegex(ContractError, message):
                list(read_batches(replace(view, keys=keys), 2))

    def test_false_slot_cannot_smuggle_a_foreign_row(self):
        from quarrybench.loader.packing import verify_frame

        view = self.view()
        _, tail = read_batches(view, 4)
        last = tail.slots[-1]
        foreign = replace(last, row=view.index['a'])
        with self.assertRaisesRegex(ContractError, 'repeat the last'):
            verify_frame(replace(tail, slots=tail.slots[:-1]+(foreign,)), 4)
        early_pad = replace(tail.slots[0], active=False)
        with self.assertRaisesRegex(ContractError, 'repeat the last'):
            verify_frame(replace(tail, slots=(early_pad,)+tail.slots[1:]), 4)

    def test_packing_budget_picks_fewer_batches_without_excess_padding(self):
        from quarrybench.loader.service import pack_budget

        plan = pack_budget(self.archive, self.manifest, 'eval', [1,3,5,8], 1)
        self.assertEqual(plan['selected']['width'], 3)
        self.assertEqual(plan['selected']['batches'], 2)
        self.assertEqual(plan['selected']['padding'], 0)
        self.assertIsNone(pack_budget(self.archive, self.manifest, 'eval', [5,8], 0)['selected'])
