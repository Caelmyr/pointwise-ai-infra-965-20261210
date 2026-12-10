from quarrybench.archive.contracts import ContractError
from quarrybench.release.service import describe, diff, issue, open_manifest, preview, selection_preview
from _corpus import Corpus


class TestRelease(Corpus):
    def test_shuffled_selection_keeps_manifest_identity(self):
        result = issue(self.archive, 'base', 'receipts', {'train': ['t4','t3','t2','t1']})
        self.assertEqual(result.key, self.manifest.key)
        self.assertEqual(open_manifest(self.archive, 'baseline'), self.manifest)

    def test_fixed_scope_keeps_full_eval(self):
        with self.assertRaisesRegex(ContractError, 'entire'):
            issue(self.archive, 'base', 'receipts', {'eval': ['f']})
        reduced = issue(self.archive, 'base', 'receipts', {'train': ['t2','t3']})
        self.assertEqual(reduced.comparison, self.manifest.comparison)
        self.assertEqual(reduced.evaluation, self.manifest.evaluation)

    def test_accepts_changed_scope_with_explanation(self):
        request = {'scope':'reissued-evaluation', 'eval':['e','f'], 'note':'cohort A reviewed separately'}
        alternate = issue(self.archive, 'base', 'receipts', request, 'limited')
        comparison = diff(self.archive, 'baseline', 'limited')
        self.assertFalse(comparison['comparable'])
        self.assertEqual(comparison['eval']['removed'], ['a','b','c','d'])
        self.assertEqual(alternate.train, self.manifest.train)
        self.assertEqual(alternate.note, request['note'])

    def test_cannot_move_rows_across_partitions(self):
        for options in ({'train':['a']}, {'train':['t2','t2']}, {'eval':['t4']}):
            with self.subTest(options=options), self.assertRaises(ContractError):
                issue(self.archive, 'base', 'receipts', options)

    def test_scoped_preview_is_read_only(self):
        before = len(list(self.archive.objects.iterdir()))
        request = {'train':['t2']}
        initial = preview(self.archive, 'base', 'receipts', request)
        summary = selection_preview(self.archive, 'base', 'receipts', request)
        self.assertEqual(summary['counts'], {'train': 1, 'eval': 6})
        self.assertEqual(initial['label_coverage']['train'], {'included':[1,0], 'excluded':[0,3]})
        self.assertEqual(len(list(self.archive.objects.iterdir())), before)

    def test_coverage_pages_include_excluded_members(self):
        release = issue(self.archive, 'base', 'receipts', {'train':['t2','t3']})
        seen = describe(self.archive, release.key, 'train', 1, 3)
        self.assertEqual(seen['available'], 4)
        self.assertEqual([item['row']['id'] for item in seen['members']], ['t2','t3','t4'])
        self.assertEqual([item['included'] for item in seen['members']], [True, True, False])

    def test_manifest_source_trace_preserves_exact_revision(self):
        from quarrybench.lineage.service import attach
        from quarrybench.release.service import source_refs
        from _corpus import links

        revision = attach(self.archive, 'base', links('revision'))
        updated = issue(self.archive, self.dataset, revision['lineage'], {'train': ['t1']})
        trace = source_refs(self.archive, updated.key)
        self.assertEqual(trace['selected'], {'train': 1, 'eval': 6})
        self.assertEqual(trace['dataset'], {'key': self.dataset, 'rows': 10})
        self.assertEqual(trace['lineage'], {'key': revision['lineage'], 'receipts': 4})
        self.assertNotEqual(trace['lineage']['key'], self.evidence)
        self.assertEqual(trace['comparison'], self.manifest.comparison)

    def test_reissued_membership_requires_approval_note_and_new_scope(self):
        with self.assertRaisesRegex(ContractError, 'scope note'):
            issue(self.archive, 'base', 'receipts', {'scope':'reissued-evaluation', 'eval':['a','b']})
        with self.assertRaisesRegex(ContractError, 'different membership'):
            issue(self.archive, 'base', 'receipts', {'scope':'reissued-evaluation','note':'new intent'})
        with self.assertRaisesRegex(ContractError, 'nonempty list'):
            issue(self.archive, 'base', 'receipts', {'scope':'reissued-evaluation','note':'empty','eval':[]})
        self.assertEqual(open_manifest(self.archive, 'baseline'), self.manifest)

    def test_saved_scope_cannot_claim_an_unrelated_comparison_key(self):
        source = self.archive.read(self.manifest.key).body
        source['comparison'] = '0' * 64
        replacement = self.archive.write('manifest', source)
        with self.assertRaisesRegex(ContractError, 'scope and membership'):
            open_manifest(self.archive, replacement.key)
        del source['note']
        missing_note = self.archive.write('manifest', source)
        with self.assertRaisesRegex(ContractError, 'missing note'):
            open_manifest(self.archive, missing_note.key)
