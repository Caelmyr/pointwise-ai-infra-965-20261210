from quarrybench.archive.contracts import ContractError
from quarrybench.learning.service import compare, fit_details, open_model, predict, predict_partition, profile, train, understand_signal
from quarrybench.release.service import issue
from _corpus import Corpus


class TestLearning(Corpus):
    def test_training_ignores_batch_padding(self):
        normal = train(self.archive, self.manifest, 1)
        padded = train(self.archive, self.manifest, 5)
        self.assertEqual(normal.key, padded.key)
        self.assertEqual(padded.train_rows, 4)
        self.assertEqual(padded.votes[0], (1,1))

    def test_tie_policy_and_prior_fallback(self):
        model = train(self.archive, self.manifest, 2)
        result = predict(self.archive, model.key, [0, 1, 6])
        self.assertEqual(result['predictions'], [1,1,1])
        self.assertEqual(profile(self.archive, model.key)['tied_signals'], [0])
        self.assertEqual(understand_signal(self.archive, model.key, 7)['basis'], 'training-prior')

    def test_manifest_selection_changes_model(self):
        reduced = issue(self.archive, 'base', 'receipts', {'train':['t2','t3','t4']})
        old = train(self.archive, self.manifest, 2)
        new = train(self.archive, reduced, 2)
        self.assertEqual((old.predict(0), new.predict(0)), (1,0))
        delta = compare(self.archive, old.key, new.key)
        self.assertEqual(delta['changed_signals'][0]['after_votes'], [1,0])
        self.assertEqual(fit_details(self.archive, new.key)['training'], ['t2','t3','t4'])

    def test_votes_cannot_describe_a_different_training_size(self):
        model = train(self.archive, self.manifest, 4)
        body = self.archive.read(model.key).body
        body['train_rows'] += 1
        bad = self.archive.write('model', body)
        with self.assertRaisesRegex(ContractError, 'vote total'):
            open_model(self.archive, bad.key)

    def test_vote_rows_must_be_unique_and_ordered(self):
        model = train(self.archive, self.manifest, 4)
        body = self.archive.read(model.key).body
        body['votes'].reverse()
        bad = self.archive.write('model', body)
        with self.assertRaisesRegex(ContractError, 'uniquely sorted'):
            open_model(self.archive, bad.key)

    def test_eval_predictions_expose_fallback_separately(self):
        reduced = issue(self.archive, 'base', 'receipts', {'train':['t2']})
        model = train(self.archive, reduced, 8)
        result = predict_partition(self.archive, model.key, self.manifest.key, start=1, limit=2)
        self.assertEqual(result['available'], 6)
        self.assertEqual(result['items'], [{'id':'b','predicted':0,'uses_fallback':False},
                                           {'id':'c','predicted':0,'uses_fallback':True}])

    def test_model_binding_uses_exact_manifest_digest(self):
        from quarrybench.learning.service import require_training_binding

        model = train(self.archive, self.manifest, 1)
        same_count = issue(self.archive, 'base', 'receipts', {'note': 'another approval'})
        self.assertEqual(len(same_count.train), model.train_rows)
        require_training_binding(model, self.manifest)
        with self.assertRaisesRegex(ContractError, 'not trained from'):
            require_training_binding(model, same_count)

    def test_trained_signal_validation_matches_ingest_contract(self):
        model = train(self.archive, self.manifest, 1)
        for signal in (True, 3.0, '1', -1, 65536):
            with self.subTest(signal=signal), self.assertRaisesRegex(ContractError, 'signal'):
                predict(self.archive, model.key, [signal])
        self.assertEqual(predict(self.archive, model.key, [65535,0])['predictions'], [1,1])
        explanation = understand_signal(self.archive, model.key, 0)
        self.assertEqual(explanation['basis'], 'feature-votes')
        self.assertEqual(explanation['votes'], [1,1])
