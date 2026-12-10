"""End-to-end independence remediation and source-equal scoring tests."""
from quarrybench.archive.contracts import ContractError
from quarrybench.lineage.service import attach, independence_audit
from quarrybench.release.service import issue, open_manifest
from quarrybench.scoring.service import open_score, outcomes, run
from quarrybench.scoring.source_score import source_equal_report
from _corpus import Corpus, links


class TestIndependenceAudit(Corpus):
    def _revision(self):
        return attach(self.archive, 'base', links('revision'))['lineage']

    def test_control_audit_flags_only_directly_crossing_eval(self):
        audit = independence_audit(self.archive, 'base', self.evidence)
        self.assertEqual(audit['affected_eval'], ['a'])
        self.assertEqual(audit['affected_ratio'], '1/6')
        self.assertEqual(audit['independent_eval_sources'], 4)
        self.assertEqual(audit['undocumented_eval'], ['f'])

    def test_revision_audit_catches_transitive_miss(self):
        revision = self._revision()
        audit = independence_audit(self.archive, 'base', revision)
        # b reaches training t1 through the a-b translation receipt.
        self.assertEqual(audit['affected_eval'], ['a', 'b'])
        self.assertEqual(audit['affected_ratio'], '1/3')
        rows = {item['id']: item for item in audit['eval_rows']}
        self.assertEqual(rows['b']['train_shared'], ['t1'])
        self.assertEqual({receipt['receipt'] for receipt in rows['b']['evidence']},
                         {'source-1', 'source-2'})
        # e and f have no receipts in the revision and stay independent.
        self.assertEqual(audit['undocumented_eval'], ['e', 'f'])
        self.assertEqual(audit['independent_eval_sources'], 4)

    def test_audit_respects_explicit_participating_membership(self):
        revision = self._revision()
        audit = independence_audit(self.archive, 'base', revision,
                                   train=['t2', 't3', 't4'])
        self.assertEqual(audit['affected_eval'], [])


class TestStrictRelease(Corpus):
    def _revision(self):
        return attach(self.archive, 'base', links('revision'))['lineage']

    def test_full_training_strict_manifest_is_rejected_under_revision(self):
        revision = self._revision()
        with self.assertRaisesRegex(ContractError, 'a, b'):
            issue(self.archive, 'base', revision, {'require_independence': True})

    def test_shrunk_training_manifest_carries_guarantee(self):
        revision = self._revision()
        manifest = issue(self.archive, 'base', revision,
                         {'train': ['t2', 't3', 't4'], 'require_independence': True},
                         'clean')
        reopened = open_manifest(self.archive, 'clean')
        self.assertEqual(reopened.train, ('t2', 't3', 't4'))
        self.assertEqual(reopened.independence['guaranteed'], True)
        self.assertEqual(reopened.independence['affected_eval'], [])
        self.assertEqual(reopened.independence['independent_eval_sources'], 4)

    def test_legacy_manifest_without_flag_remains_readable(self):
        manifest = issue(self.archive, 'base', self._revision(), {}, 'legacy')
        self.assertIsNone(open_manifest(self.archive, 'legacy').independence)
        self.assertEqual(manifest.evaluation, ('a', 'b', 'c', 'd', 'e', 'f'))

    def test_reissued_scope_moves_affected_sources_out_of_eval(self):
        revision = self._revision()
        manifest = issue(
            self.archive, 'base', revision,
            {'scope': 'reissued-evaluation', 'eval': ['c', 'd', 'e', 'f'],
             'require_independence': True, 'note': 'remove same-source eval'},
            'reissued')
        self.assertEqual(manifest.evaluation, ('c', 'd', 'e', 'f'))
        self.assertEqual(manifest.train, ('t1', 't2', 't3', 't4'))
        self.assertEqual(manifest.independence['independent_eval_sources'], 3)


class TestPaddingAndSourceScore(Corpus):
    def _clean_manifest(self):
        revision = attach(self.archive, 'base', links('revision'))['lineage']
        return issue(self.archive, 'base', revision,
                     {'train': ['t2', 't3', 't4'], 'require_independence': True},
                     'clean')

    def test_padding_slots_never_enter_score_or_prediction_table(self):
        manifest = self._clean_manifest()
        for width in (1, 5):
            verdict = run(self.archive, manifest.key, width)
            self.assertEqual(verdict['planned'], 6)
            self.assertEqual(verdict['scored'], 6)
            detail = outcomes(self.archive, verdict['publication'], 0, 500)
            self.assertEqual(detail['count'], 6)
            self.assertTrue(all(row['active'] for row in detail['outcomes']))

    def test_width_one_and_five_produce_identical_model_and_score(self):
        manifest = self._clean_manifest()
        first = run(self.archive, manifest.key, 1, 'w1')
        fifth = run(self.archive, manifest.key, 5, 'w5')
        self.assertEqual(first['model'], fifth['model'])
        self.assertEqual(first['confusion'], fifth['confusion'])
        self.assertEqual(first['accuracy'], fifth['accuracy'])
        reopened_one = open_score(self.archive, 'w1')
        reopened_five = open_score(self.archive, 'w5')
        for field in ('manifest', 'model', 'scope', 'comparison', 'planned', 'scored',
                      'correct', 'accuracy', 'confusion'):
            self.assertEqual(reopened_one[field], reopened_five[field], field)
        # The prediction tables differ only in batch/offset positioning.
        left = outcomes(self.archive, 'w1')['outcomes']
        right = outcomes(self.archive, 'w5')['outcomes']
        self.assertEqual([(r['id'], r['predicted']) for r in left],
                         [(r['id'], r['predicted']) for r in right])
        self.assertEqual([r['offset'] for r in right], [0, 1, 2, 3, 4, 0])

    def test_source_equal_score_weights_each_independent_source_once(self):
        manifest = self._clean_manifest()
        verdict = run(self.archive, manifest.key, 1, 'clean-score')
        report = source_equal_report(self.archive, 'clean-score')
        self.assertEqual(report['independent_eval_sources'], 4)
        # Row accuracy is 4/6 = 2/3; source-equal is the mean of per-source
        # accuracies (1, 1, 0, 0) / 4 = 1/2.
        self.assertEqual(report['row_accuracy'], '2/3')
        self.assertEqual(report['source_equal_accuracy'], '1/2')
        # Multi-sample source keeps every sample's own prediction record.
        multi = [item for item in report['sources'] if item['source'] == 'source-01'][0]
        self.assertEqual(multi['members'], ['a', 'b'])
        self.assertEqual(multi['support'], 2)
        self.assertEqual(len(multi['records']), 2)
        self.assertEqual(verdict['manifest'], manifest.key)

    def test_preview_reports_audit_without_persisting_anything(self):
        from quarrybench.release.service import preview
        revision = attach(self.archive, 'base', links('revision'))['lineage']
        before = len(list(self.archive.objects.iterdir()))
        result = preview(self.archive, 'base', revision,
                         {'train': ['t2', 't3', 't4'], 'require_independence': True})
        self.assertEqual(result['independence_audit']['affected_eval'], [])
        self.assertEqual(result['membership']['independence']['guaranteed'], True)
        self.assertEqual(len(list(self.archive.objects.iterdir())), before)


class TestSourceScoreWeighting(Corpus):
    def test_large_source_does_not_dominate_equal_weight(self):
        # Build a corpus where one source holds three eval samples and another
        # source holds one; row and source-equal accuracy must diverge.
        rows = [
            {'id': 'tr1', 'partition': 'train', 'signal': 0, 'label': 0, 'content': 'tr1'},
            {'id': 'tr2', 'partition': 'train', 'signal': 1, 'label': 1, 'content': 'tr2'},
            {'id': 'e1', 'partition': 'eval', 'signal': 0, 'label': 0, 'content': 'e1'},
            {'id': 'e2', 'partition': 'eval', 'signal': 0, 'label': 0, 'content': 'e2'},
            {'id': 'e3', 'partition': 'eval', 'signal': 0, 'label': 0, 'content': 'e3'},
            {'id': 'e4', 'partition': 'eval', 'signal': 1, 'label': 0, 'content': 'e4'},
        ]
        from quarrybench.intake.service import ingest
        dataset = ingest(self.archive, rows)['dataset']
        # e1,e2,e3 share one source; e4 is a separate (undocumented) source.
        receipts = [{'left': 'e1', 'right': 'e2', 'relation': 'crop', 'receipt': 'r1'},
                    {'left': 'e2', 'right': 'e3', 'relation': 'variant', 'receipt': 'r2'}]
        ledger = attach(self.archive, dataset, receipts)['lineage']
        manifest = issue(self.archive, dataset, ledger, {'require_independence': True})
        verdict = run(self.archive, manifest.key, 5, 'weighted')
        report = source_equal_report(self.archive, 'weighted')
        # signal 0 -> predicted 0 (three correct), signal 1 -> predicted 1 (one wrong).
        self.assertEqual(verdict['confusion'], [3, 1, 0, 0])
        self.assertEqual(report['row_accuracy'], '3/4')
        # Two independent sources: the 3-sample source scores 1, the singleton 0.
        self.assertEqual(report['independent_eval_sources'], 2)
        self.assertEqual(report['source_equal_accuracy'], '1/2')
        supports = sorted(item['support'] for item in report['sources'])
        self.assertEqual(supports, [1, 3])


class TestAuditEntryPoints(Corpus):
    def test_http_routes_expose_new_actions(self):
        from quarrybench.http import route
        _, routes = route(self.archive, 'GET', '/routes')
        paths = {item['path'] for item in routes['routes']}
        self.assertIn('/api/independence-audit', paths)
        self.assertIn('/api/source-score', paths)

    def test_http_independence_audit_post(self):
        from quarrybench.http import route
        revision = attach(self.archive, 'base', links('revision'))['lineage']
        status, body = route(
            self.archive, 'POST', '/api/independence-audit',
            ('{"dataset_ref":"base","evidence_ref":"%s"}' % revision).encode())
        self.assertEqual(status, 200)
        self.assertEqual(body['affected_eval'], ['a', 'b'])

    def test_http_source_score_get_uses_reference_parameter(self):
        from quarrybench.http import route
        revision = attach(self.archive, 'base', links('revision'))['lineage']
        manifest = issue(self.archive, 'base', revision,
                         {'train': ['t2', 't3', 't4'], 'require_independence': True})
        run(self.archive, manifest.key, 5, 'http-score')
        status, body = route(self.archive, 'GET',
                             '/api/source-score?reference=http-score')
        self.assertEqual(status, 200)
        self.assertEqual(body['source_equal_accuracy'], '1/2')
        self.assertEqual(body['independent_eval_sources'], 4)

    def test_invalid_strict_flag_is_rejected(self):
        revision = attach(self.archive, 'base', links('revision'))['lineage']
        with self.assertRaisesRegex(ContractError, 'require_independence'):
            issue(self.archive, 'base', revision, {'require_independence': 'yes'})
