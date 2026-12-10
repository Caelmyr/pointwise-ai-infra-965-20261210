from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import unittest

from quarrybench.archive.contracts import Conflict, ContractError, MissingRecord
from quarrybench.archive.service import Archive


class TestArchive(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.archive = Archive(folder.name)

    def test_canonical_object_key(self):
        first = self.archive.write('test', {'x': 1, 'y': 2})
        second = self.archive.write('test', {'y': 2, 'x': 1})
        self.assertEqual(first.key, second.key)
        self.assertNotEqual(first.key, self.archive.write('different', first.body).key)

    def test_tampering_is_detected(self):
        item = self.archive.write('dataset', {'rows': []})
        (self.archive.objects / item.key).write_text('{}')
        with self.assertRaisesRegex(ContractError, 'checksum mismatch'):
            self.archive.read(item.key)

    def test_unsafe_names_rejected(self):
        item = self.archive.write('object', {'a': 1})
        for bad in ('../object', '/test', '', 'a/b', None):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                self.archive.name(bad, item)
        self.assertEqual(self.archive.inventory(), [])

    def test_reusing_name_is_idempotent(self):
        item = self.archive.write('dataset', {'rows': []})
        first = self.archive.name('same', item)
        self.assertEqual(self.archive.name('same', item), first)
        self.assertEqual(self.archive.resolve('same', 'dataset'), item)
        with self.assertRaisesRegex(ContractError, 'kind'):
            self.archive.resolve('same', 'manifest')
        with self.assertRaises(MissingRecord):
            self.archive.resolve('missing', 'dataset')

    def test_concurrent_name_has_one_winner(self):
        records = [self.archive.write('model', {'v': version}) for version in (1, 2)]
        def publish(item):
            try:
                return self.archive.name('named', item).key
            except Conflict:
                return None
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(publish, records))
        self.assertEqual(sum(key is not None for key in results), 1)
        saved = self.archive.resolve('named', 'model')
        self.assertIn(saved.key, results)
        self.assertEqual(self.archive.inventory('model')[0]['key'], saved.key)

    def test_nonfinite_or_nonobject_records_are_rejected(self):
        for body in ([1], {'value': float('nan')}):
            with self.subTest(body=body), self.assertRaises(ContractError):
                self.archive.write('test', body)
        self.assertEqual(list(self.archive.objects.iterdir()), [])

    def test_verification_reopens_latest_objects_via_new_handle(self):
        expected = {'fold': 'série', 'count': 3}
        record = self.archive.write('dataset', expected)
        self.archive.name('published', record)
        reopened = Archive(self.archive.root)
        findings = reopened.verify_named('published', 'dataset')
        self.assertEqual(findings['pointer']['key'], record.key)
        self.assertGreater(findings['payload_bytes'], len(expected))
        with self.assertRaisesRegex(ContractError, 'expected model'):
            reopened.verify_named('published', 'model')
        (reopened.objects / record.key).unlink()
        with self.assertRaises(MissingRecord):
            reopened.verify_named('published', 'dataset')

    def test_pointer_envelope_is_bound_to_its_filename(self):
        model = self.archive.write('model', {'revision': 1})
        self.archive.name('first', model)
        source = self.archive.names / 'first'
        unexpected = self.archive.names / 'second'
        unexpected.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ContractError, 'pointer name mismatch'):
            self.archive.resolve('second', 'model')
        self.assertEqual(self.archive.resolve('first', 'model'), model)
