from quarrybench.archive.contracts import ContractError
from quarrybench.release.service import issue
from quarrybench.scoring.service import compare, errors, open_score, outcomes, run
from _corpus import Corpus


class TestScoring(Corpus):
    def test_real_publication_from_named_manifest(self):
        score = run(self.archive, 'baseline', 1, 'review')
        self.assertEqual(score['accuracy'], '1/2')
        self.assertEqual(score['planned'], score['scored'])
        self.assertEqual(score['confusion'], [0,3,0,3])
        self.assertEqual(open_score(self.archive, 'review'), score)

    def test_outcome_pages_preserve_predicted_label_and_offset(self):
        score = run(self.archive, 'baseline', 2)
        rows = outcomes(self.archive, score['publication'], 1, 2)
        self.assertEqual(rows['count'], 6)
        self.assertEqual([(row['id'],row['label'],row['predicted'],row['offset']) for row in rows['outcomes']],
                         [('b',0,1,1),('c',1,1,0)])

    def test_error_list_points_to_consumed_rows(self):
        score = run(self.archive, 'baseline', 3)
        details = errors(self.archive, score['publication'])
        self.assertEqual([row['id'] for row in details['false_positives']], ['a','b','f'])
        self.assertEqual(details['false_negatives'], [])

    def test_comparison_rejects_unlike_scopes(self):
        changed = issue(self.archive, 'base', 'receipts', {'scope':'reissued-evaluation','note':'relaunch','eval':['e','f']})
        left = run(self.archive, 'baseline', 1)
        right = run(self.archive, changed.key, 1)
        with self.assertRaisesRegex(ContractError, 'different evaluation memberships'):
            compare(self.archive, left['publication'], right['publication'])

    def test_comparison_reports_exact_accuracy_change(self):
        changed = issue(self.archive, 'base', 'receipts', {'train':['t2','t3','t4']})
        left = run(self.archive, 'baseline', 1)
        right = run(self.archive, changed.key, 1)
        verdict = compare(self.archive, left['publication'], right['publication'])
        self.assertEqual(verdict['accuracy_delta'], '1/6')
        self.assertEqual(verdict['scored_delta'], 0)

    def test_prediction_table_must_belong_to_published_model(self):
        score = run(self.archive, 'baseline', 3)
        predictions = self.archive.read(score['predictions']).body
        predictions['model'] = '1' * 64
        bad = self.archive.write('predictions', predictions)
        body = self.archive.read(score['publication']).body
        body['predictions'] = bad.key
        replacement = self.archive.write('score', body)
        with self.assertRaisesRegex(ContractError, 'different run'):
            outcomes(self.archive, replacement.key)

    def test_prediction_table_confusion_must_match_released_record(self):
        score = run(self.archive, 'baseline', 3)
        predictions = self.archive.read(score['predictions']).body
        predictions['outcomes'][0]['predicted'] = 0
        altered_table = self.archive.write('predictions', predictions)
        score_body = self.archive.read(score['publication']).body
        score_body['predictions'] = altered_table.key
        altered_score = self.archive.write('score', score_body)
        with self.assertRaisesRegex(ContractError, 'disagree with reported confusion'):
            outcomes(self.archive, altered_score.key)
        self.assertEqual(outcomes(self.archive, score['publication'])['count'], 6)

    def test_score_cannot_point_at_model_from_another_manifest(self):
        chosen = issue(self.archive, 'base', 'receipts', {'train':['t2', 't3']})
        old_run = run(self.archive, self.manifest.key, 1)
        new_run = run(self.archive, chosen.key, 1)
        source = self.archive.read(new_run['publication']).body
        source['model'] = old_run['model']
        incorrect = self.archive.write('score', source)
        with self.assertRaisesRegex(ContractError, 'not trained from'):
            open_score(self.archive, incorrect.key)
        self.assertEqual(open_score(self.archive, new_run['publication'])['manifest'], chosen.key)

    def test_predictor_batch_positions_are_audited_at_read_time(self):
        score = run(self.archive, 'baseline', 3)
        table = self.archive.read(score['predictions']).body
        table['outcomes'][1]['offset'] = 0
        table_key = self.archive.write('predictions', table).key
        body = self.archive.read(score['publication']).body
        body['predictions'] = table_key
        key = self.archive.write('score', body).key
        with self.assertRaisesRegex(ContractError, 'position in batch'):
            outcomes(self.archive, key)

    def test_class_with_zero_predicted_rows_has_unavailable_precision(self):
        from quarrybench.scoring.service import class_metrics

        run(self.archive, 'baseline', 1, 'class-check')
        report = class_metrics(self.archive, 'class-check')
        self.assertEqual(report['basis'], 'scored-rows')
        self.assertEqual(report['classes'], [
            {'label':0, 'support':3, 'predicted':0, 'precision':None, 'recall':'0'},
            {'label':1, 'support':3, 'predicted':6, 'precision':'1/2', 'recall':'1'},
        ])
