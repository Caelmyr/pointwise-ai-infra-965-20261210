from ..archive.contracts import ContractError
from ..learning.service import open_model, require_training_binding, train
from ..loader.service import dataset_view, read_batches
from ..release.service import open_manifest, require_comparable
from .contracts import parse_publication, verify_outcomes
from .row_report import RowReport, class_report, score_changes, summarize_errors


def run(archive, reference, width, name=None):
    manifest = open_manifest(archive, reference)
    model = train(archive, manifest, width)
    view = dataset_view(archive, manifest, 'eval')
    report = RowReport(model)
    for frame in read_batches(view, width):
        report.evaluate(frame)
    predictions = archive.write('predictions', {'manifest': manifest.key, 'model': model.key,
                                               'outcomes': report.table()})
    body = {'format': 1, 'manifest': manifest.key, 'model': model.key, 'predictions': predictions.key,
            'scope': manifest.scope, 'comparison': manifest.comparison,
            'width': width, 'planned': len(view.keys), **report.metrics()}
    record = archive.write('score', body)
    if name is not None:
        archive.name(name, record)
    return parse_publication(record).summary()


def open_score(archive, reference):
    publication = parse_publication(archive.resolve(reference, 'score'))
    manifest = open_manifest(archive, publication.manifest)
    if (manifest.comparison != publication.comparison or manifest.scope != publication.scope or
            len(manifest.evaluation) != publication.planned):
        raise ContractError('published score scope disagrees with manifest')
    require_training_binding(open_model(archive, publication.model), manifest)
    return publication.summary()


def outcomes(archive, reference, start=0, limit=50):
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 500:
        raise ContractError('outcome page requires nonnegative start and limit from 1 to 500')
    publication = open_score(archive, reference)
    rows = _read_outcomes(archive, publication)
    return {'publication': publication['publication'], 'start': start, 'count': len(rows),
            'outcomes': rows[start:start + limit]}


def errors(archive, reference):
    publication = open_score(archive, reference)
    rows = _read_outcomes(archive, publication)
    return {'publication': publication['publication'], **summarize_errors(rows)}


def compare(archive, before_ref, after_ref):
    left = open_score(archive, before_ref)
    right = open_score(archive, after_ref)
    require_comparable(open_manifest(archive, left['manifest']), open_manifest(archive, right['manifest']))
    return {'before': left['publication'], 'after': right['publication'], **score_changes(left, right)}


def _read_outcomes(archive, publication):
    saved = archive.read(publication['predictions'], 'predictions').body
    if saved.get('model') != publication['model'] or saved.get('manifest') != publication['manifest']:
        raise ContractError('prediction table belongs to a different run')
    rows = saved.get('outcomes')
    verify_outcomes(rows, publication)
    return rows


def class_metrics(archive, reference):
    publication = open_score(archive, reference)
    return {'publication': publication['publication'], 'basis': 'scored-rows',
            'classes': class_report(publication['confusion'])}
