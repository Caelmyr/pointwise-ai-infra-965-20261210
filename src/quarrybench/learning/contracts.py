from dataclasses import dataclass

from ..archive.contracts import ContractError, checksum
from ..intake.contracts import MAX_SIGNAL, whole


@dataclass(frozen=True)
class VoteModel:
    key: str
    manifest: str
    train_rows: int
    fallback: int
    votes: dict[int, tuple[int, int]]

    def predict(self, signal):
        whole(signal, 'signal', 0, MAX_SIGNAL)
        counts = self.votes.get(signal)
        if counts is None:
            return self.fallback
        return int(counts[1] >= counts[0])

    def summary(self):
        return {'model': self.key, 'manifest': self.manifest, 'train_rows': self.train_rows,
                'fallback': self.fallback, 'signals': len(self.votes)}


def verify_votes(raw):
    if not isinstance(raw, list) or not raw:
        raise ContractError('model must contain votes')
    previous = -1
    votes = {}
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ContractError('vote row requires signal and two counts')
        signal = whole(entry[0], 'signal', 0, MAX_SIGNAL)
        zeros = whole(entry[1], 'zero votes', 0, 100000)
        ones = whole(entry[2], 'one votes', 0, 100000)
        if signal <= previous or zeros + ones == 0:
            raise ContractError('model votes must be uniquely sorted and nonempty')
        votes[signal] = (zeros, ones)
        previous = signal
    return votes


def decode_model(record):
    body = record.body
    if body.get('format') != 1:
        raise ContractError('unrecognized model format')
    manifest = checksum(body.get('manifest'))
    trained = whole(body.get('train_rows'), 'train rows', 1, 100000)
    fallback = whole(body.get('fallback'), 'fallback', 0, 1)
    votes = verify_votes(body.get('votes'))
    zeros = sum(pair[0] for pair in votes.values())
    ones = sum(pair[1] for pair in votes.values())
    if zeros + ones != trained or fallback != int(ones >= zeros):
        raise ContractError('vote total or fallback disagrees with training summary')
    return VoteModel(record.key, manifest, trained, fallback, votes)
