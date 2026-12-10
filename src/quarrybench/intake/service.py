import json

from ..archive.contracts import ContractError
from .contracts import Dataset
from .inspection import feature_support, inventory, normalize, row_changes


LINE_LIMIT = 32768
ROW_LIMIT = 100000


def read_ndjson(stream):
    rows = []
    for number, line in enumerate(stream, 1):
        if number > ROW_LIMIT:
            raise ContractError(f'dataset input exceeds {ROW_LIMIT} lines')
        if len(line) > LINE_LIMIT:
            raise ContractError(f'line {number} exceeds {LINE_LIMIT} characters')
        if not line.strip():
            continue
        try:
            fields = json.loads(line)
        except ValueError as error:
            raise ContractError(f'invalid sample JSON at line {number}') from error
        rows.append(fields)
    return rows


def ingest(archive, raw, name=None):
    if not isinstance(raw, list) or len(raw) > ROW_LIMIT:
        raise ContractError(f'expected at most {ROW_LIMIT} sample rows')
    rows = normalize(raw)
    snapshot = archive.write('dataset', {'version': 1, 'rows': [row.as_dict() for row in rows]})
    if name is not None:
        archive.name(name, snapshot)
    return {'dataset': snapshot.key, **inventory(rows)}


def open_dataset(archive, reference):
    record = archive.resolve(reference, 'dataset')
    if record.body.get('version') != 1:
        raise ContractError('unrecognized dataset format')
    return Dataset(record.key, normalize(record.body.get('rows')))


def inspect(archive, reference):
    snapshot = open_dataset(archive, reference)
    return {'dataset': snapshot.key, **inventory(snapshot.rows)}


def support(archive, reference):
    dataset = open_dataset(archive, reference)
    return {'dataset': dataset.key, **feature_support(dataset.rows)}


def revisions(archive, before_ref, after_ref):
    before = open_dataset(archive, before_ref)
    after = open_dataset(archive, after_ref)
    return {'before': before.key, 'after': after.key, **row_changes(before, after)}


def read_page(archive, reference, partition, start=0, limit=50):
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 500:
        raise ContractError('sample page requires nonnegative start and limit from 1 to 500')
    dataset = open_dataset(archive, reference)
    rows = dataset.partition(partition)
    return {'dataset': dataset.key, 'partition': partition, 'start': start,
            'available': len(rows), 'rows': [row.as_dict() for row in rows[start:start + limit]]}
