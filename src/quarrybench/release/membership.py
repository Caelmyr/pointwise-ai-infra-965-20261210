from ..archive.contracts import ContractError, digest, encode
from ..lineage.sources import build_source_audit


def _approved(requested, rows, partition):
    existing = tuple(row.key for row in rows.partition(partition))
    if requested is None:
        return existing
    unknown = set(requested).difference(existing)
    if unknown:
        raise ContractError(f'outside {partition} partition: {", ".join(sorted(unknown))}')
    return tuple(sorted(requested))


def comparison_key(dataset, evaluation, scope):
    return digest(encode({'dataset': dataset.key, 'evaluation': list(evaluation), 'scope': scope}))


def independence_summary(dataset, links, train, evaluation):
    """Compact audit block embedded in a strict manifest."""
    audit = build_source_audit(dataset.index(), links, list(train), list(evaluation))
    return {'guaranteed': True,
            'affected_eval': audit['affected_eval'],
            'undocumented_eval': audit['undocumented_eval'],
            'independent_eval_sources': audit['independent_eval_sources'],
            'affected_ratio': audit['affected_ratio']}


def manifest_body(dataset, lineage, request):
    train = _approved(request.train, dataset, 'train')
    evaluation = _approved(request.evaluation, dataset, 'eval')
    expected = len(dataset.partition('eval'))
    if request.scope == 'fixed-benchmark' and len(evaluation) != expected:
        raise ContractError('fixed benchmark requires its entire evaluation membership')
    if request.scope == 'reissued-evaluation' and len(evaluation) == expected:
        raise ContractError('reissued evaluation requires a different membership')
    if request.require_independence:
        audit = build_source_audit(dataset.index(), lineage.links, list(train), list(evaluation))
        if audit['affected_eval']:
            raise ContractError(
                'confirmed-source independence violated by eval samples: '
                + ', '.join(audit['affected_eval']))
    body = {'format': 1, 'dataset': dataset.key, 'lineage': lineage.key, 'scope': request.scope,
            'train': list(train), 'eval': list(evaluation), 'note': request.note,
            'comparison': comparison_key(dataset, evaluation, request.scope)}
    if request.require_independence:
        body['independence'] = independence_summary(dataset, lineage.links, train, evaluation)
    return body


def label_coverage(dataset, manifest):
    rows = dataset.index()
    summary = {}
    for part in ('train', 'eval'):
        baseline = [0, 0]
        included = [0, 0]
        for row in dataset.partition(part):
            baseline[row.label] += 1
        for key in manifest[part]:
            included[rows[key].label] += 1
        summary[part] = {'included': included, 'excluded': [a - b for a, b in zip(baseline, included)]}
    return summary


def cohort_membership(dataset, manifest, part):
    if part not in ('train', 'eval'):
        raise ContractError('partition must be train or eval')
    active = set(manifest[part])
    for row in dataset.partition(part):
        yield {'row': row.as_dict(), 'included': row.key in active}


def explicit_selection(body):
    fields = ('scope', 'note', 'train', 'eval')
    missing = [name for name in fields if name not in body]
    if missing:
        raise ContractError(f'manifest is missing {", ".join(missing)}')
    selection = {name: body[name] for name in fields}
    if body.get('independence', {}).get('guaranteed'):
        selection['require_independence'] = True
    return selection
