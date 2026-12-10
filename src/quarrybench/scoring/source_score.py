"""Source-equal evaluation scoring.

Each independent confirmed source contributes the same weight, no matter how
many valid eval samples it contains.  Within a source every sample still gets
its own prediction and scoring record, so a multi-sample source is never
represented by a single row.  Samples without receipts are independent
singleton sources.
"""
from fractions import Fraction

from ..archive.contracts import ContractError
from ..intake.service import open_dataset
from ..lineage.service import open_ledger
from ..lineage.sources import eval_source_groups
from ..release.service import open_manifest
from .service import _read_outcomes, parse_publication


def source_equal_report(archive, reference):
    publication = parse_publication(archive.resolve(reference, 'score'))
    manifest = open_manifest(archive, publication.manifest)
    if len(manifest.evaluation) != publication.planned:
        raise ContractError('source score requires the full manifest evaluation scope')
    outcomes = _read_outcomes(archive, publication.summary())
    if not all(row['active'] for row in outcomes):
        raise ContractError('source score must be built from active prediction rows only')
    rows_by_id = {row['id']: row for row in outcomes}
    if set(rows_by_id) != set(manifest.evaluation):
        raise ContractError('prediction table does not cover the manifest evaluation members')

    dataset = open_dataset(archive, manifest.dataset)
    ledger = open_ledger(archive, manifest.lineage, dataset)
    groups = eval_source_groups(dataset.index(), ledger.links, list(manifest.evaluation))

    per_source = []
    source_accuracy = Fraction(0)
    for group in groups:
        members = list(group['members'])
        records = [rows_by_id[key] for key in members]
        correct = sum(1 for record in records if record['label'] == record['predicted'])
        within = Fraction(correct, len(records))
        source_accuracy += within
        per_source.append({'source': group['source'], 'documented': group['documented'],
                           'members': members, 'support': len(records),
                           'correct': correct,
                           'within_source_accuracy': str(within),
                           'records': [{'id': record['id'], 'label': record['label'],
                                        'predicted': record['predicted'],
                                        'batch': record['batch'], 'offset': record['offset'],
                                        'active': record['active']} for record in records]})
    independent_sources = len(groups)
    equal_accuracy = source_accuracy / independent_sources
    row_accuracy = Fraction(publication.correct, publication.scored)
    return {'publication': publication.key, 'manifest': manifest.key,
            'scope': manifest.scope, 'width': publication.width,
            'independent_eval_sources': independent_sources,
            'scored_samples': publication.scored,
            'row_accuracy': str(row_accuracy),
            'source_equal_accuracy': str(equal_accuracy),
            'source_equal_accuracy_decimal': f'{float(equal_accuracy):.6f}',
            'equal_weight_per_source': f'1/{independent_sources}',
            'sources': per_source}
