from dataclasses import dataclass

from ..archive.contracts import ContractError, identifier


PARTITIONS = ('train', 'eval')
MAX_SIGNAL = 65535


def whole(value, field, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ContractError(f'{field} must be an integer in [{low}, {high}]')
    return value


@dataclass(frozen=True)
class Row:
    key: str
    part: str
    signal: int
    label: int
    content: str

    @classmethod
    def read(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {'id', 'partition', 'signal', 'label', 'content'}:
            raise ContractError('row requires id, partition, signal, label, content')
        part = raw['partition']
        if part not in PARTITIONS:
            raise ContractError(f'invalid partition {part!r}')
        text = raw['content']
        if not isinstance(text, str) or not text or len(text) > 4096:
            raise ContractError('content requires 1–4096 characters')
        return cls(identifier(raw['id'], 'sample id'), part,
                   whole(raw['signal'], 'signal', 0, MAX_SIGNAL),
                   whole(raw['label'], 'label', 0, 1), text)

    def as_dict(self):
        return {'id': self.key, 'partition': self.part, 'signal': self.signal,
                'label': self.label, 'content': self.content}


@dataclass(frozen=True)
class Dataset:
    key: str
    rows: tuple[Row, ...]

    def index(self):
        return {row.key: row for row in self.rows}

    def partition(self, part):
        if part not in PARTITIONS:
            raise ContractError(f'invalid partition {part!r}')
        return tuple(row for row in self.rows if row.part == part)
