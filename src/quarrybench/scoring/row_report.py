from fractions import Fraction

from ..archive.contracts import ContractError
from .contracts import Outcome


class RowReport:
    """Legacy row counter used for dense input blocks."""

    def __init__(self, model):
        self.model = model
        self.outcomes = []
        self.confusion = [0, 0, 0, 0]

    def evaluate(self, frame):
        if frame.partition != 'eval':
            raise ContractError('row report requires evaluation frames')
        for slot in frame.slots:
            if not slot.active:
                # Loader padding keeps fixed tensor shapes; it is never scored.
                continue
            row = slot.row
            predicted = self.model.predict(row.signal)
            self.outcomes.append(Outcome(row.key, row.label, predicted, frame.index,
                                         slot.offset, slot.active))
            self.confusion[row.label * 2 + predicted] += 1

    def metrics(self):
        return {'scored': len(self.outcomes), 'correct': self.confusion[0] + self.confusion[3],
                'confusion': self.confusion.copy()}

    def table(self):
        return [item.as_dict() for item in self.outcomes]


def summarize_errors(rows):
    false_positives = []
    false_negatives = []
    for row in rows:
        label, decision = row['label'], row['predicted']
        if label == decision:
            continue
        target = false_positives if decision else false_negatives
        target.append({'id': row['id'], 'batch': row['batch'], 'offset': row['offset'],
                       'active': row['active']})
    return {'false_positives': false_positives, 'false_negatives': false_negatives}


def score_changes(left, right):
    first = Fraction(left['correct'], left['scored'])
    second = Fraction(right['correct'], right['scored'])
    labels = ('true_negative', 'false_positive', 'false_negative', 'true_positive')
    return {'accuracy_delta': str(second - first),
            'scored_delta': right['scored'] - left['scored'],
            'confusion_delta': {label: new - old for label, old, new in
                                zip(labels, left['confusion'], right['confusion'])}}


def _rate(numerator, denominator):
    if denominator == 0:
        return None
    return str(Fraction(numerator, denominator))


def class_report(confusion):
    negative, false_positive, false_negative, positive = confusion
    values = ((0, negative, false_negative, false_positive),
              (1, positive, false_positive, false_negative))
    return [{'label': label, 'support': correct + missed, 'predicted': correct + false_alarm,
             'precision': _rate(correct, correct + false_alarm), 'recall': _rate(correct, correct + missed)}
            for label, correct, false_alarm, missed in values]
