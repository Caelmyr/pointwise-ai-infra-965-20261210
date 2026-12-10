from io import StringIO

from quarrybench.archive.contracts import ContractError
from quarrybench.intake.service import ingest, inspect, open_dataset, read_ndjson, revisions, support
from _corpus import Corpus


class TestIntake(Corpus):
    def test_unordered_retry_keeps_same_identity(self):
        self.assertEqual(ingest(self.archive, list(reversed(self.rows)))['dataset'], self.dataset)
        self.assertEqual(open_dataset(self.archive, 'base').partition('train')[0].key, 't1')

    def test_duplicate_rows_and_boolean_signals_are_rejected(self):
        bad_versions = [self.rows + [self.rows[0]],
                        [dict(self.rows[0], signal=True)] + self.rows[1:]]
        for rows in bad_versions:
            with self.subTest(row=rows[0]), self.assertRaises(ContractError):
                ingest(self.archive, rows)

    def test_exact_content_overlap_from_distinct_ids(self):
        changed = [dict(row, content='same') if row['id'] in ('t1', 'a', 'b') else row for row in self.rows]
        key = ingest(self.archive, changed)['dataset']
        findings = inspect(self.archive, key)
        self.assertEqual(findings['cross_eval_rows'], 2)
        self.assertEqual(findings['cross_content'][0]['eval'], ['a', 'b'])
        self.assertEqual(findings['cross_content'][0]['train'], ['t1'])

    def test_partition_and_label_margins(self):
        result = inspect(self.archive, self.dataset)
        self.assertEqual(result['partitions']['eval'], {'rows': 6, 'labels': {'0': 3, '1': 3}})
        self.assertEqual(result['unique_content'], 10)
        self.assertEqual(result['cross_content'], [])

    def test_snapshot_changes_report_label_and_content(self):
        changed = [dict(row, label=1, signal=2, content='edited') if row['id'] == 'a' else row for row in self.rows]
        delta = revisions(self.archive, 'base', ingest(self.archive, changed)['dataset'])
        for field in ('relabeled', 'signal_changed', 'content_changed'):
            self.assertEqual(delta[field], ['a'])
        self.assertEqual(delta['moved'], [])

    def test_ndjson_error_records_source_line(self):
        with self.assertRaisesRegex(ContractError, 'line 3'):
            read_ndjson(StringIO('{"label":1}\n\n{\n'))
        self.assertEqual(read_ndjson(StringIO('\n\n')), [])

    def test_feature_support_includes_missing_training_bins(self):
        changed = [dict(row, signal=5) if row['id'] == 'a' else row for row in self.rows]
        report = support(self.archive, ingest(self.archive, changed)['dataset'])
        self.assertEqual(report['eval_only'], [5])
        self.assertEqual(report['frequencies'][-1], {'signal': 5, 'train': [0, 0], 'eval': [1, 0]})

    def test_review_page_uses_canonical_partition_offsets(self):
        from quarrybench.intake.service import read_page

        page = read_page(self.archive, self.dataset, 'train', 1, 2)
        self.assertEqual(page['dataset'], self.dataset)
        self.assertEqual(page['available'], 4)
        self.assertEqual(page['start'], 1)
        self.assertEqual([row['id'] for row in page['rows']], ['t2', 't3'])
        self.assertTrue(all(row['partition'] == 'train' for row in page['rows']))
        self.assertEqual(read_page(self.archive, self.dataset, 'train', 4)['rows'], [])
        with self.assertRaises(ContractError):
            read_page(self.archive, self.dataset, 'train', 0, 501)

    def test_sample_snapshot_preserves_unicode_content_distinctions(self):
        first = [dict(row, content='量化 café 🧪') if row['id'] == 'a' else row for row in self.rows]
        second = [dict(row, content='量化 cafe\u0301 🧪') if row['id'] == 'a' else row for row in self.rows]
        canonical = ingest(self.archive, first)['dataset']
        variant = ingest(self.archive, second)['dataset']
        self.assertNotEqual(canonical, variant)
        self.assertEqual(open_dataset(self.archive, canonical).index()['a'].content, '量化 café 🧪')
        self.assertEqual(revisions(self.archive, canonical, variant)['content_changed'], ['a'])
