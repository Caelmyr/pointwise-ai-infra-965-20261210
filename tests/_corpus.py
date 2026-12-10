import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quarrybench.archive.service import Archive
from quarrybench.intake.service import ingest, read_ndjson
from quarrybench.lineage.service import attach
from quarrybench.release.service import issue


FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def samples():
    with (FIXTURES / 'samples.ndjson').open() as stream:
        return read_ndjson(stream)


def links(name='control'):
    return json.loads((FIXTURES / f'receipts-{name}.json').read_text())


class Corpus(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Archive(directory.name)
        self.rows = samples()
        self.dataset = ingest(self.archive, self.rows, 'base')['dataset']
        self.evidence = attach(self.archive, self.dataset, links(), 'receipts')['lineage']
        self.manifest = issue(self.archive, 'base', 'receipts', {}, 'baseline')
