from collections import defaultdict

from ..archive.contracts import ContractError


class Fit:
    def __init__(self):
        self.bins = defaultdict(lambda: [0, 0])
        self.training = set()
        self.totals = [0, 0]

    def observe(self, frame):
        if frame.partition != 'train':
            raise ContractError('trainer requires train frames')
        for slot in frame.present():
            row = slot.row
            if row.key in self.training:
                raise ContractError(f'repeated training row {row.key}')
            self.training.add(row.key)
            self.bins[row.signal][row.label] += 1
            self.totals[row.label] += 1

    def finish(self, manifest):
        expected = set(manifest.train)
        if self.training != expected:
            missing = expected.difference(self.training)
            unexpected = self.training.difference(expected)
            raise ContractError(f'training membership mismatch ({len(missing)} missing, '
                                f'{len(unexpected)} unexpected)')
        return {'format': 1, 'manifest': manifest.key, 'train_rows': len(self.training),
                'fallback': int(self.totals[1] >= self.totals[0]),
                'votes': [[signal, *self.bins[signal]] for signal in sorted(self.bins)]}


def model_changes(before, after):
    changes = []
    for signal in sorted(before.votes.keys() | after.votes.keys()):
        old_prediction = before.predict(signal)
        new_prediction = after.predict(signal)
        if old_prediction != new_prediction:
            changes.append({'signal': signal, 'before': old_prediction, 'after': new_prediction,
                            'before_votes': list(before.votes.get(signal, (0, 0))),
                            'after_votes': list(after.votes.get(signal, (0, 0)))})
    return {'changed_signals': changes,
            'new_support': sorted(after.votes.keys() - before.votes.keys()),
            'lost_support': sorted(before.votes.keys() - after.votes.keys()),
            'fallback_changed': before.fallback != after.fallback}


def training_profile(model):
    ties = []
    unanimous = []
    disagreement = 0
    for signal, pair in model.votes.items():
        zeros, ones = pair
        if zeros == ones:
            ties.append(signal)
        if not zeros or not ones:
            unanimous.append(signal)
        disagreement += min(zeros, ones)
    return {'tied_signals': ties, 'unanimous_signals': unanimous,
            'minority_votes': disagreement, 'majority_votes': model.train_rows - disagreement}
