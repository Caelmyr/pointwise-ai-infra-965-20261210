from collections import Counter
from itertools import islice

from ..archive.contracts import ContractError
from ..intake.contracts import PARTITIONS
from ..intake.service import open_dataset
from .contracts import DataView, batch_width
from .packing import frames, verify_stream, verify_view, window_layout


def dataset_view(archive, manifest, partition):
    if partition not in PARTITIONS:
        raise ContractError(f'unknown partition {partition!r}')
    dataset = open_dataset(archive, manifest.dataset)
    keys = manifest.train if partition == 'train' else manifest.evaluation
    index = {row.key: row for row in dataset.partition(partition)}
    return DataView(manifest.key, partition, keys, index)


def read_batches(view, width):
    batch_width(width)
    verify_view(view)
    yield from verify_stream(view, frames(view, width), width)


def trace(archive, manifest, partition, width, start=0, limit=20):
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ContractError('trace requires nonnegative start and limit from 1 to 100')
    view = dataset_view(archive, manifest, partition)
    sample = [frame.trace() for frame in read_window(view, width, start, limit)]
    layout = window_layout(len(view.keys), width)
    tally = {field: layout[field] for field in ('active', 'padding', 'batches')}
    return {'manifest': view.manifest, 'partition': partition, 'width': width,
            **tally, 'start': start, 'frames': sample}


def label_counts(view, width):
    counts = Counter({0: 0, 1: 0})
    for frame in read_batches(view, width):
        counts.update(slot.row.label for slot in frame.present())
    return counts


def layout(archive, manifest, partition, width):
    view = dataset_view(archive, manifest, partition)
    return {'manifest': manifest.key, 'partition': partition, 'width': width,
            **window_layout(len(view.keys), width)}


def compare_widths(archive, manifest, partition, widths):
    if not isinstance(widths, list) or not widths or len(widths) > 20:
        raise ContractError('at least one and at most twenty widths are required')
    view = dataset_view(archive, manifest, partition)
    options = []
    for width in widths:
        sizing = window_layout(len(view.keys), width)
        physical = sizing['active'] + sizing['padding']
        options.append({'width': width, **sizing, 'physical': physical})
    return {'manifest': manifest.key, 'partition': partition, 'options': options}


def slot_totals(view, width):
    counts = Counter({'active': 0, 'padding': 0})
    for frame in read_batches(view, width):
        for slot in frame.slots:
            counts['active' if slot.active else 'padding'] += 1
    return dict(counts)


def read_window(view, width, first, count):
    width = batch_width(width)
    if type(first) is not int or first < 0 or type(count) is not int or not 1 <= count <= 100:
        raise ContractError('window requires nonnegative first batch and count from 1 to 100')
    return tuple(islice(read_batches(view, width), first, first + count))


def pack_budget(archive, manifest, partition, widths, max_padding):
    if type(max_padding) is not int or max_padding < 0:
        raise ContractError('padding budget requires a nonnegative slot count')
    comparison = compare_widths(archive, manifest, partition, widths)
    feasible = [option for option in comparison['options'] if option['padding'] <= max_padding]
    chosen = min(feasible, key=lambda option: (option['batches'], option['padding'], option['width']),
                 default=None)
    return {**comparison, 'padding_budget': max_padding, 'selected': chosen}
