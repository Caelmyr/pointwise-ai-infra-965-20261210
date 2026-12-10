from ..archive.contracts import ContractError
from .contracts import Batch, Slot, batch_width


def slots_for(keys, sample_index, width):
    for offset, key in enumerate(keys):
        try:
            row = sample_index[key]
        except KeyError as error:
            raise ContractError(f'manifest sample {key} is absent') from error
        yield Slot(offset, row, True)
    row = sample_index[keys[-1]]
    for offset in range(len(keys), width):
        yield Slot(offset, row, False)


def frames(view, width):
    batch_width(width)
    for batch_index, start in enumerate(range(0, len(view.keys), width)):
        keys = view.keys[start:start + width]
        slots = tuple(slots_for(keys, view.index, width))
        yield Batch(batch_index, view.partition, slots)


def verify_frame(batch, width):
    if len(batch.slots) != width:
        raise ContractError('batch contains wrong number of slots')
    previous = None
    for offset, slot in enumerate(batch.slots):
        if slot.offset != offset or slot.row.part != batch.partition:
            raise ContractError('batch slot offset or partition mismatch')
        if slot.active:
            if previous is not None and not previous.active:
                raise ContractError('active slot follows padding')
        elif previous is None or slot.row != previous.row:
            raise ContractError('padding must repeat the last active row')
        previous = slot


def window_layout(row_count, width):
    width = batch_width(width)
    if type(row_count) is not int or row_count < 0:
        raise ContractError('row count must be a nonnegative integer')
    whole, tail = divmod(row_count, width)
    return {'active': row_count, 'full_batches': whole, 'batches': whole + bool(tail),
            'tail_active': tail, 'padding': width - tail if tail else 0}


def verify_stream(view, batches, width):
    cursor = 0
    for index, frame in enumerate(batches):
        if frame.index != index or frame.partition != view.partition:
            raise ContractError('batch stream identity mismatch')
        verify_frame(frame, width)
        actual = tuple(slot.row.key for slot in frame.present())
        expected = view.keys[cursor:cursor + width]
        if actual != expected:
            raise ContractError('batch stream membership mismatch')
        cursor += len(actual)
        yield frame
    if cursor != len(view.keys):
        raise ContractError('batch stream ended before full membership')


def verify_view(view):
    if not view.keys:
        raise ContractError('data view requires at least one selected row')
    seen = set()
    for key in view.keys:
        if key in seen:
            raise ContractError(f'data view repeats row {key}')
        row = view.index.get(key)
        if row is None:
            raise ContractError(f'data view has no row {key}')
        if row.key != key or row.part != view.partition:
            raise ContractError(f'data view has mismatched row {key}')
        seen.add(key)
