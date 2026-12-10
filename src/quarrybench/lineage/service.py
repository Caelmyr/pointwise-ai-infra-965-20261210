from ..archive.contracts import ContractError
from ..intake.service import open_dataset
from .contracts import Ledger
from .direct import coverage, direct_census, normalized_links, receipt_changes
from .sources import build_source_audit, crossing_components


RECEIPT_LIMIT = 200000


def attach(archive, dataset_ref, raw, name=None):
    dataset = open_dataset(archive, dataset_ref)
    if not isinstance(raw, list) or len(raw) > RECEIPT_LIMIT:
        raise ContractError(f'expected up to {RECEIPT_LIMIT} receipts')
    index = dataset.index()
    links = normalized_links(raw, index)
    recorded = archive.write('lineage', {'dataset': dataset.key, 'format': 1,
                                        'links': [link.as_dict() for link in links]})
    if name is not None:
        archive.name(name, recorded)
    return {'lineage': recorded.key, 'dataset': dataset.key, **direct_census(links, index)}


def open_ledger(archive, reference, dataset):
    record = archive.resolve(reference, 'lineage')
    if record.body.get('format') != 1:
        raise ContractError('unrecognized lineage format')
    if record.body.get('dataset') != dataset.key:
        raise ContractError('evidence belongs to a different dataset')
    return Ledger(record.key, dataset.key, normalized_links(record.body.get('links'), dataset.index()))


def inspect(archive, dataset_ref, evidence_ref):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, evidence_ref, dataset)
    return {'lineage': ledger.key, 'dataset': dataset.key,
            **direct_census(ledger.links, dataset.index())}


def receipt_details(archive, dataset_ref, evidence_ref, sample):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, evidence_ref, dataset)
    rows = dataset.index()
    try:
        anchor = rows[sample]
    except KeyError as error:
        raise ContractError(f'unknown sample {sample}') from error
    adjacent = []
    for link in ledger.links:
        if sample not in link.pair:
            continue
        peer = link.right if sample == link.left else link.left
        adjacent.append({'peer': peer, 'peer_partition': rows[peer].part,
                         'relation': link.relation, 'receipt': link.receipt})
    return {'lineage': ledger.key, 'sample': anchor.key, 'partition': anchor.part,
            'adjacent': adjacent}


def receipt_history(archive, dataset_ref, before_ref, after_ref):
    dataset = open_dataset(archive, dataset_ref)
    before = open_ledger(archive, before_ref, dataset)
    after = open_ledger(archive, after_ref, dataset)
    return {'dataset': dataset.key, 'before': before.key, 'after': after.key,
            **receipt_changes(before, after)}


def receipt_coverage(archive, dataset_ref, lineage_ref):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, lineage_ref, dataset)
    return {'lineage': ledger.key, **coverage(ledger.links, dataset.index())}


def quality_queue(archive, dataset_ref, lineage_ref):
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, lineage_ref, dataset)
    index = dataset.index()
    disagree = []
    for link in ledger.links:
        first, second = (index[key] for key in link.pair)
        if first.label != second.label:
            disagree.append({'evidence': link.as_dict(),
                             'labels': {first.key: first.label, second.key: second.label}})
    return {'lineage': ledger.key, 'label_review': disagree}


def list_confirmations(archive, dataset_ref, lineage_ref, relation=None, start=0, limit=50):
    from .contracts import RELATIONS

    if relation is not None and relation not in RELATIONS:
        raise ContractError(f'unknown receipt relation {relation!r}')
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 500:
        raise ContractError('receipt page requires nonnegative start and limit from 1 to 500')
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, lineage_ref, dataset)
    found = [link for link in ledger.links if relation is None or link.relation == relation]
    return {'lineage': ledger.key, 'available': len(found), 'start': start,
            'receipts': [link.as_dict() for link in found[start:start + limit]]}


def independence_audit(archive, dataset_ref, evidence_ref, train=None, eval=None):
    """Audit transitive same-source overlap between participating partitions.

    Unlike the direct census, receipt chains are closed transitively: an eval
    sample whose confirmed source reaches a training sample through several
    receipts (with different ids or text) is still reported as affected.
    """
    dataset = open_dataset(archive, dataset_ref)
    ledger = open_ledger(archive, evidence_ref, dataset)
    audit = build_source_audit(dataset.index(), ledger.links, train, eval)
    return {'dataset': dataset.key, 'lineage': ledger.key, **audit}


def overlap_clashes(index, links, train_keys, eval_keys):
    """Structured crossing sources used to enforce release independence."""
    return crossing_components(index, links, train_keys, eval_keys)
