from dataclasses import dataclass

from ..archive.contracts import ContractError
from ..intake.contracts import Row


MAX_WIDTH = 4096


def batch_width(value):
    if type(value) is not int or not 1 <= value <= MAX_WIDTH:
        raise ContractError(f'batch width must be an integer from 1 to {MAX_WIDTH}')
    return value


@dataclass(frozen=True)
class Slot:
    offset: int
    row: Row
    active: bool

    def trace(self):
        return {'offset': self.offset, 'id': self.row.key, 'active': self.active}


@dataclass(frozen=True)
class Batch:
    index: int
    partition: str
    slots: tuple[Slot, ...]

    def present(self):
        return (slot for slot in self.slots if slot.active)

    def trace(self):
        return {'index': self.index, 'partition': self.partition,
                'slots': [slot.trace() for slot in self.slots]}


@dataclass(frozen=True)
class DataView:
    manifest: str
    partition: str
    keys: tuple[str, ...]
    index: dict[str, Row]
