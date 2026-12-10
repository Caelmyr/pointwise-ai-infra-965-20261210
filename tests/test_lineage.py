from quarrybench.archive.contracts import ContractError
from quarrybench.intake.service import ingest
from quarrybench.lineage.service import (attach, inspect, quality_queue, receipt_coverage,
                                         receipt_details, receipt_history)
from _corpus import Corpus, links


class TestLineage(Corpus):
    def test_same_receipt_replayed_in_reverse_is_idempotent(self):
        raw = links()
        first = raw[0]
        reverse = dict(first, left=first['right'], right=first['left'])
        actual = attach(self.archive, 'base', raw + [reverse])
        self.assertEqual(actual['lineage'], self.evidence)
        self.assertEqual(actual['receipt_count'], 4)

    def test_receipts_for_same_pair_do_not_duplicate_count(self):
        raw = links()
        actual = attach(self.archive, 'base', raw + [dict(raw[0], receipt='other-confirmation')])
        self.assertEqual(actual['unique_pairs'], 4)
        self.assertEqual(actual['direct_eval_rows'], ['a'])
        self.assertCountEqual(actual['crossing_pairs'][0]['receipts'], ['source-1', 'other-confirmation'])

    def test_conflicting_and_unbound_receipts_rejected(self):
        for extra in (dict(links()[0], relation='variant'), dict(links()[0], right='absent')):
            with self.assertRaises(ContractError):
                attach(self.archive, 'base', links() + [extra])

    def test_evidence_remains_bound_to_dataset_revision(self):
        edited = [dict(row, content=row['content']+' corrected') for row in self.rows]
        new = ingest(self.archive, edited)['dataset']
        with self.assertRaisesRegex(ContractError, 'different dataset'):
            inspect(self.archive, new, self.evidence)

    def test_receipt_history_and_visibility(self):
        revision = attach(self.archive, 'base', links('revision'))
        diff = receipt_history(self.archive, 'base', self.evidence, revision['lineage'])
        self.assertEqual(len(diff['changed']), 3)
        self.assertEqual(diff['added'], [])
        adjacent = receipt_details(self.archive, 'base', revision['lineage'], 'a')
        self.assertEqual({item['peer'] for item in adjacent['adjacent']}, {'b', 't1'})

    def test_coverage_does_not_count_endpoints_twice(self):
        report = receipt_coverage(self.archive, 'base', self.evidence)
        self.assertEqual(report['support']['eval'], {'documented': 5, 'undocumented': 1})
        review = quality_queue(self.archive, 'base', self.evidence)
        self.assertEqual(review['label_review'][0]['labels'], {'a': 0, 't1': 1})

    def test_confirmations_can_be_paged_independently_of_pair_counts(self):
        from quarrybench.lineage.service import list_confirmations

        data = links()
        result = attach(self.archive, 'base', data + [dict(data[0], receipt='other')])
        requested = list_confirmations(self.archive, 'base', result['lineage'], relation='crop', start=1, limit=1)
        self.assertEqual(requested['available'], 2)
        self.assertEqual(requested['start'], 1)
        self.assertEqual(len(requested['receipts']), 1)
        self.assertEqual(requested['receipts'][0]['receipt'], 'source-1')
        with self.assertRaises(ContractError):
            list_confirmations(self.archive, 'base', result['lineage'], relation='similar')

    def test_first_evidence_capture_accepts_no_receipts(self):
        registered = attach(self.archive, 'base', [], 'new-register')
        self.assertEqual(registered['crossing_pairs'], [])
        self.assertEqual(registered['receipt_count'], 0)
        report = receipt_coverage(self.archive, 'base', 'new-register')
        self.assertEqual(report['observed_relations'], {})
        self.assertEqual(report['support']['train'], {'documented': 0, 'undocumented': 4})
        self.assertEqual(report['support']['eval'], {'documented': 0, 'undocumented': 6})
        self.assertEqual(receipt_details(self.archive, 'base', 'new-register', 't3')['adjacent'], [])
