from itertools import islice

from ..archive.contracts import ContractError
from ..intake.service import open_dataset
from ..lineage.service import open_ledger
from ..lineage.sources import build_source_audit
from .contracts import Manifest, ScopeRequest
from .membership import cohort_membership, explicit_selection, label_coverage, manifest_body


def _assemble(record):
    fields = record.body
    return Manifest(record.key, fields['dataset'], fields['lineage'], fields['scope'],
                    tuple(fields['train']), tuple(fields['eval']), fields['comparison'],
                    fields['note'], fields.get('independence'))


def issue(archive, dataset_ref, lineage_ref, fields, name=None):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, lineage_ref, dataset)
    request = ScopeRequest.read(fields)
    record = archive.write('manifest', manifest_body(dataset, ledger, request))
    if name is not None:
        archive.name(name, record)
    return _assemble(record)


def open_manifest(archive, reference):
    record = archive.resolve(reference, 'manifest')
    body = record.body
    if body.get('format') != 1:
        raise ContractError('unrecognized manifest format')
    dataset = open_dataset(archive, body.get('dataset'))
    ledger = open_ledger(archive, body.get('lineage'), dataset)
    request = ScopeRequest.read(explicit_selection(body))
    if body != manifest_body(dataset, ledger, request):
        raise ContractError('manifest scope and membership disagree')
    return _assemble(record)


def diff(archive, left_reference, right_reference):
    left = open_manifest(archive, left_reference)
    right = open_manifest(archive, right_reference)
    if left.dataset != right.dataset:
        raise ContractError('membership diff requires the same dataset')
    result = {'left': left.key, 'right': right.key, 'comparable': left.comparison == right.comparison}
    for partition, before, after in (('train', left.train, right.train),
                                     ('eval', left.evaluation, right.evaluation)):
        result[partition] = {'added': sorted(set(after).difference(before)),
                             'removed': sorted(set(before).difference(after))}
    return result


def preview(archive, dataset_ref, lineage_ref, fields):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, lineage_ref, dataset)
    request = ScopeRequest.read(fields)
    body = manifest_body(dataset, ledger, request)
    audit = build_source_audit(dataset.index(), ledger.links, body['train'], body['eval'])
    return {'membership': body, 'label_coverage': label_coverage(dataset, body),
            'independence_audit': audit}


def describe(archive, reference, part, start=0, limit=50):
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 500:
        raise ContractError('membership page requires nonnegative start and limit from 1 to 500')
    manifest = open_manifest(archive, reference)
    dataset = open_dataset(archive, manifest.dataset)
    selected = list(islice(cohort_membership(dataset, manifest.as_dict(), part), start, start + limit))
    return {'manifest': manifest.key, 'partition': part, 'start': start,
            'available': len(dataset.partition(part)), 'members': selected}


def require_comparable(left, right):
    if left.comparison != right.comparison:
        raise ContractError('reports cover different evaluation memberships')
    return left.comparison


def selection_preview(archive, dataset_ref, lineage_ref, fields):
    item = preview(archive, dataset_ref, lineage_ref, fields)
    return {'scope': item['membership']['scope'], 'comparison': item['membership']['comparison'],
            'counts': {part: len(item['membership'][part]) for part in ('train', 'eval')},
            'labels': item['label_coverage']}


def source_refs(archive, reference):
    manifest = open_manifest(archive, reference)
    dataset = open_dataset(archive, manifest.dataset)
    evidence = open_ledger(archive, manifest.lineage, dataset)
    return {'manifest': manifest.key, 'scope': manifest.scope, 'comparison': manifest.comparison,
            'dataset': {'key': dataset.key, 'rows': len(dataset.rows)},
            'lineage': {'key': evidence.key, 'receipts': len(evidence.links)},
            'selected': {'train': len(manifest.train), 'eval': len(manifest.evaluation)}}
