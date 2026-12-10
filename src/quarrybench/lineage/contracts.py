from dataclasses import dataclass

from ..archive.contracts import ContractError, identifier


RELATIONS = ('variant', 'crop', 'translation', 'release-copy')


@dataclass(frozen=True, order=True)
class Link:
    left: str
    right: str
    relation: str
    receipt: str

    @classmethod
    def read(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {'left', 'right', 'relation', 'receipt'}:
            raise ContractError('evidence requires left, right, relation and receipt')
        endpoints = sorted(identifier(raw[field], field) for field in ('left', 'right'))
        if endpoints[0] == endpoints[1]:
            raise ContractError('evidence cannot link a row to itself')
        relation = raw['relation']
        if relation not in RELATIONS:
            raise ContractError(f'unrecognized relation {relation!r}')
        return cls(*endpoints, relation, identifier(raw['receipt'], 'receipt'))

    @property
    def pair(self):
        return self.left, self.right

    def as_dict(self):
        return {'left': self.left, 'right': self.right, 'relation': self.relation,
                'receipt': self.receipt}


@dataclass(frozen=True)
class Ledger:
    key: str
    dataset: str
    links: tuple[Link, ...]

    def export(self):
        return [link.as_dict() for link in self.links]
