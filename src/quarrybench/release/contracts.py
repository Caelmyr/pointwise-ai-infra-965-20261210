from dataclasses import dataclass

from ..archive.contracts import ContractError, identifier


SCOPES = ('fixed-benchmark', 'reissued-evaluation')


def selection(raw, field):
    if not isinstance(raw, list) or not raw:
        raise ContractError(f'{field} must be a nonempty list')
    keys = tuple(identifier(item, field) for item in raw)
    if len(set(keys)) != len(keys):
        raise ContractError(f'duplicate sample in {field}')
    return keys


@dataclass(frozen=True)
class ScopeRequest:
    scope: str
    note: str
    train: tuple[str, ...] | None
    evaluation: tuple[str, ...] | None
    require_independence: bool

    @classmethod
    def read(cls, fields):
        if not isinstance(fields, dict) or set(fields) - {'scope', 'note', 'train', 'eval',
                                                          'require_independence'}:
            raise ContractError('scope request accepts scope, note, train, eval and '
                                'require_independence')
        scope = fields.get('scope', 'fixed-benchmark')
        if scope not in SCOPES:
            raise ContractError(f'unknown scope {scope!r}')
        note = fields.get('note', '')
        if not isinstance(note, str) or len(note) > 240:
            raise ContractError('scope note must have at most 240 characters')
        if scope == 'reissued-evaluation' and not note.strip():
            raise ContractError('reissued evaluation requires a scope note')
        strict = fields.get('require_independence', False)
        if not isinstance(strict, bool):
            raise ContractError('require_independence must be a boolean')
        train = selection(fields['train'], 'train') if 'train' in fields else None
        evaluation = selection(fields['eval'], 'eval') if 'eval' in fields else None
        return cls(scope, note, train, evaluation, strict)


@dataclass(frozen=True)
class Manifest:
    key: str
    dataset: str
    lineage: str
    scope: str
    train: tuple[str, ...]
    evaluation: tuple[str, ...]
    comparison: str
    note: str
    independence: dict | None = None

    def as_dict(self):
        body = {'manifest': self.key, 'dataset': self.dataset, 'lineage': self.lineage,
                'scope': self.scope, 'train': list(self.train), 'eval': list(self.evaluation),
                'comparison': self.comparison, 'note': self.note}
        if self.independence is not None:
            body['independence'] = self.independence
        return body
