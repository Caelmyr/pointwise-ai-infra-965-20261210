from ..archive.contracts import ContractError
from ..loader.service import dataset_view, read_batches
from ..release.service import open_manifest
from .contracts import decode_model
from .votes import Fit, model_changes, training_profile


def train(archive, manifest, width):
    train_input = dataset_view(archive, manifest, 'train')
    fit = Fit()
    for frame in read_batches(train_input, width):
        fit.observe(frame)
    return decode_model(archive.write('model', fit.finish(manifest)))


def open_model(archive, reference):
    return decode_model(archive.resolve(reference, 'model'))


def predict(archive, reference, signals):
    if not isinstance(signals, list) or len(signals) > 5000:
        raise ContractError('supply a list of up to 5000 signals')
    model = open_model(archive, reference)
    return {'model': model.key, 'predictions': [model.predict(signal) for signal in signals]}


def fit_details(archive, reference):
    model = open_model(archive, reference)
    manifest = open_manifest(archive, model.manifest)
    require_training_binding(model, manifest)
    bins = [{'signal': signal, 'zeros': pair[0], 'ones': pair[1],
             'prediction': model.predict(signal)} for signal, pair in model.votes.items()]
    return {**model.summary(), 'scope': manifest.scope, 'training': list(manifest.train),
            'votes': bins}


def compare(archive, before_ref, after_ref):
    before = open_model(archive, before_ref)
    after = open_model(archive, after_ref)
    return {'before': before.key, 'after': after.key, **model_changes(before, after)}


def profile(archive, reference):
    model = open_model(archive, reference)
    return {**model.summary(), **training_profile(model)}


def predict_partition(archive, model_ref, manifest_ref, start=0, limit=50):
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 500:
        raise ContractError('prediction page requires nonnegative start and limit from 1 to 500')
    model = open_model(archive, model_ref)
    manifest = open_manifest(archive, manifest_ref)
    view = dataset_view(archive, manifest, 'eval')
    items = []
    for key in view.keys[start:start + limit]:
        row = view.index[key]
        items.append({'id': key, 'predicted': model.predict(row.signal),
                      'uses_fallback': row.signal not in model.votes})
    return {'model': model.key, 'manifest': manifest.key, 'start': start,
            'available': len(view.keys), 'items': items}


def understand_signal(archive, reference, signal):
    model = open_model(archive, reference)
    prediction = model.predict(signal)
    counts = model.votes.get(signal)
    if counts is None:
        return {'model': model.key, 'signal': signal, 'prediction': prediction,
                'rows': 0, 'basis': 'training-prior'}
    return {'model': model.key, 'signal': signal, 'prediction': prediction,
            'rows': sum(counts), 'basis': 'feature-votes', 'votes': list(counts)}


def require_training_binding(model, manifest):
    if model.manifest != manifest.key:
        raise ContractError('model was not trained from this manifest')
    if len(manifest.train) != model.train_rows:
        raise ContractError('model training count does not match its manifest')
