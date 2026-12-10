from dataclasses import dataclass

from .archive.contracts import ContractError
from .intake import service as intake
from .learning import service as learning
from .lineage import service as lineage
from .loader import service as loader
from .release import service as release
from .scoring import service as scoring
from .scoring.source_score import source_equal_report


@dataclass(frozen=True)
class Action:
    method: str
    description: str
    operation: object


def _issue(archive, dataset, lineage, fields, name=None):
    return release.issue(archive, dataset, lineage, fields, name).as_dict()


def _layout(archive, manifest, part, widths):
    return loader.compare_widths(archive, release.open_manifest(archive, manifest), part, widths)


def _budget(archive, manifest, part, widths, max_padding):
    return loader.pack_budget(archive, release.open_manifest(archive, manifest), part, widths, max_padding)


def _trace(archive, manifest, part, width, start=0, limit=20):
    return loader.trace(archive, release.open_manifest(archive, manifest), part, width, start, limit)


def _verify_named(archive, name, kind=None):
    return archive.verify_named(name, kind)


def _catalog(archive, kind=None):
    return {'records': archive.inventory(kind)}


ACTIONS = {
    'ingest': Action('POST', 'create a sample snapshot', intake.ingest),
    'dataset': Action('GET', 'inspect sample inventory', intake.inspect),
    'features': Action('GET', 'inspect label support by feature', intake.support),
    'dataset-page': Action('GET', 'read an original sample page', intake.read_page),
    'dataset-diff': Action('GET', 'compare dataset revisions', intake.revisions),
    'attach': Action('POST', 'attach provenance receipts to a snapshot', lineage.attach),
    'lineage': Action('GET', 'inspect direct provenance', lineage.inspect),
    'receipt-page': Action('GET', 'page through submitted confirmations', lineage.list_confirmations),
    'receipts': Action('GET', 'look up receipts touching one sample', lineage.receipt_details),
    'receipt-coverage': Action('GET', 'inspect receipt coverage', lineage.receipt_coverage),
    'receipt-diff': Action('GET', 'compare provenance revisions', lineage.receipt_history),
    'label-review': Action('GET', 'inspect linked samples with differing labels', lineage.quality_queue),
    'independence-audit': Action('POST', 'audit transitive same-source overlap across partitions',
                                 lineage.independence_audit),
    'issue': Action('POST', 'issue a manifest from selected members', _issue),
    'scope-summary': Action('POST', 'review selection counts and labels', release.selection_preview),
    'preview': Action('POST', 'review the selected scope and label counts', release.preview),
    'manifest-diff': Action('GET', 'compare two manifest memberships', release.diff),
    'manifest-sources': Action('GET', 'read input references for a release', release.source_refs),
    'membership': Action('GET', 'page through selection and exclusions', release.describe),
    'layout': Action('POST', 'inspect candidate physical batch widths', _layout),
    'pack-budget': Action('POST', 'pick a candidate width within a padding budget', _budget),
    'trace': Action('POST', 'trace physical carrier slots', _trace),
    'run': Action('POST', 'train and publish evaluation', scoring.run),
    'score': Action('GET', 'read a published score', scoring.open_score),
    'outcomes': Action('GET', 'page through published predictions', scoring.outcomes),
    'class-metrics': Action('GET', 'read row-level class precision and recall', scoring.class_metrics),
    'errors': Action('GET', 'view mistaken predictions', scoring.errors),
    'score-diff': Action('GET', 'compare scores under the same scope', scoring.compare),
    'source-score': Action('GET', 'score with equal weight per independent eval source',
                           source_equal_report),
    'model': Action('GET', 'inspect learned votes and training members', learning.fit_details),
    'vote-profile': Action('GET', 'inspect unanimity and tied features', learning.profile),
    'model-diff': Action('GET', 'compare two fitted models', learning.compare),
    'explain-signal': Action('POST', 'explain one feature decision', learning.understand_signal),
    'predict': Action('POST', 'predict from a persisted model', learning.predict),
    'predict-eval': Action('GET', 'predict signals for a named eval partition', learning.predict_partition),
    'verify-name': Action('GET', 'verify a published object', _verify_named),
    'catalog': Action('GET', 'list published names', _catalog),
}


def execute(archive, action, payload):
    if action not in ACTIONS:
        raise ContractError(f'unknown action {action}')
    if not isinstance(payload, dict):
        raise ContractError('action arguments must be an object')
    from inspect import signature

    operation = ACTIONS[action].operation
    try:
        args = signature(operation).bind(archive, **payload)
    except TypeError as error:
        raise ContractError(f'invalid action arguments: {error}') from error
    return operation(*args.args, **args.kwargs)
