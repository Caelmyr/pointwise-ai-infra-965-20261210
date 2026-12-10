from dataclasses import dataclass
from fractions import Fraction

from ..archive.contracts import ContractError, checksum, identifier
from ..intake.contracts import whole
from ..loader.contracts import batch_width
from ..release.contracts import SCOPES


@dataclass(frozen=True)
class Outcome:
    sample: str
    label: int
    predicted: int
    batch: int
    offset: int
    active: bool

    def as_dict(self):
        return {'id': self.sample, 'label': self.label, 'predicted': self.predicted,
                'batch': self.batch, 'offset': self.offset, 'active': self.active}


@dataclass(frozen=True)
class Publication:
    key: str
    manifest: str
    model: str
    predictions: str
    scope: str
    comparison: str
    width: int
    planned: int
    scored: int
    correct: int
    confusion: tuple[int, int, int, int]

    def summary(self):
        accuracy = Fraction(self.correct, self.scored)
        return {'publication': self.key, 'manifest': self.manifest, 'model': self.model,
                'predictions': self.predictions, 'scope': self.scope, 'comparison': self.comparison,
                'width': self.width, 'planned': self.planned, 'scored': self.scored,
                'correct': self.correct, 'accuracy': str(accuracy),
                'confusion': list(self.confusion)}


def parse_publication(record):
    body = record.body
    if body.get('format') != 1:
        raise ContractError('unrecognized score format')
    keys = [checksum(body.get(name)) for name in ('manifest', 'model', 'predictions')]
    confusion = body.get('confusion')
    if (not isinstance(confusion, list) or len(confusion) != 4 or
            any(type(value) is not int or value < 0 for value in confusion)):
        raise ContractError('invalid confusion matrix')
    scored, correct = sum(confusion), confusion[0] + confusion[3]
    if scored == 0 or body.get('scored') != scored or body.get('correct') != correct:
        raise ContractError('score totals disagree with confusion matrix')
    scope = body.get('scope')
    if scope not in SCOPES:
        raise ContractError('invalid score scope')
    width = batch_width(body.get('width'))
    planned = whole(body.get('planned'), 'planned evaluation rows', 1, 100000)
    return Publication(record.key, *keys, scope, checksum(body.get('comparison')),
                       width, planned, scored, correct, tuple(confusion))


def verify_outcomes(rows, publication):
    if not isinstance(rows, list) or len(rows) != publication['scored']:
        raise ContractError('prediction table row count disagrees with score')
    confusion = [0, 0, 0, 0]
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get('active')) is not bool:
            raise ContractError('prediction row requires an active flag')
        identifier(row.get('id'), 'prediction sample')
        if (row.get('batch'), row.get('offset')) != divmod(index, publication['width']):
            raise ContractError('invalid prediction position in batch')
        truth = whole(row.get('label'), 'label', 0, 1)
        prediction = whole(row.get('predicted'), 'prediction', 0, 1)
        confusion[truth * 2 + prediction] += 1
    if confusion != publication['confusion']:
        raise ContractError('prediction outcomes disagree with reported confusion')
