from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc

from .archive.contracts import ContractError
from .archive.service import Archive
from .intake.service import ingest, open_dataset, read_ndjson
from .lineage.service import attach
from .learning.service import open_model, train
from .loader.service import dataset_view, read_batches
from .release.service import issue
from .scoring.service import run


def demo(archive, fixture_dir):
    import json

    source = Path(fixture_dir)
    with (source / 'samples.ndjson').open(encoding='utf-8') as stream:
        data = ingest(archive, read_ndjson(stream), 'demo-corpus')
    receipt_file = source / 'receipts-demo.json'
    evidence = attach(archive, data['dataset'], json.loads(receipt_file.read_text()), 'demo-evidence')
    manifest = issue(archive, data['dataset'], evidence['lineage'], {}, 'demo-manifest')
    verdict = run(archive, manifest.key, 1, 'demo-report')
    return {'inventory': data, 'direct_evidence': evidence, 'manifest': manifest.as_dict(),
            'row_report': verdict}


def synthesize(n, rng):
    rows = []
    for index in range(n):
        signal = rng.randrange(32)
        label = (signal + rng.randrange(3)) % 2
        rows.append({'id': f's{index:07}', 'partition': 'eval' if index % 3 == 0 else 'train',
                     'signal': signal, 'label': label, 'content': f'Example {index} input {signal}'})
    return rows


def _prepare(archive, rows):
    dataset = ingest(archive, rows)['dataset']
    receipts = attach(archive, dataset, [])['lineage']
    return issue(archive, dataset, receipts, {})


def bench(samples, repeats, width):
    if not 30 <= samples <= 25000 or not 3 <= repeats <= 20:
        raise ContractError('bench accepts 30–25000 samples and 3–20 repeats')
    rows = synthesize(samples, random.Random(1384))
    timings = []
    with TemporaryDirectory(prefix='quarrybench-bench-') as directory:
        archive = Archive(directory)
        manifest = _prepare(archive, rows)
        tracemalloc.start()
        try:
            for _ in range(repeats):
                start = perf_counter()
                run(archive, manifest.key, width)
                timings.append(perf_counter() - start)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return {'samples': samples, 'repeats': repeats, 'batch_width': width,
            'rows_per_second': round(samples * repeats / sum(timings), 1),
            'p95_ms': round(quantiles(timings, n=20, method='inclusive')[-1] * 1000, 3),
            'peak_bytes': peak}


def fuzz(cases, seed):
    if not 1 <= cases <= 1000:
        raise ContractError('fuzz accepts 1–1000 cases')
    rng = random.Random(seed)
    with TemporaryDirectory(prefix='quarrybench-fuzz-') as directory:
        archive = Archive(directory)
        for _ in range(cases):
            rows = synthesize(rng.randint(5, 45), rng)
            manifest = _prepare(archive, rows)
            original = manifest.dataset
            rng.shuffle(rows)
            if ingest(archive, rows)['dataset'] != original:
                raise RuntimeError('sample order changed dataset identity')
            width = rng.randint(1, 12)
            for partition in ('train', 'eval'):
                view = dataset_view(archive, manifest, partition)
                batch_rows = [slot.row.key for frame in read_batches(view, width) for slot in frame.present()]
                expected = [row.key for row in open_dataset(archive, original).partition(partition)]
                if batch_rows != expected:
                    raise RuntimeError('masked rows changed dataset membership')
            published = run(archive, manifest.key, 1)
            _check_batched_fit(archive, manifest, width, published['model'], rows)
            independent = _reference_row_score(rows)
            if published['confusion'] != independent:
                raise RuntimeError('unbatched row score differs from count reference')
    return {'cases': cases, 'seed': seed, 'result': 'agree'}


def _reference_row_score(rows):
    labels = defaultdict(Counter)
    training_labels = Counter()
    for row in rows:
        if row['partition'] == 'train':
            labels[row['signal']][row['label']] += 1
            training_labels[row['label']] += 1
    matrix = [0, 0, 0, 0]
    for row in rows:
        if row['partition'] == 'eval':
            use = labels.get(row['signal'], training_labels)
            predicted = max((0, 1), key=lambda label: (use[label], label))
            matrix[2 * row['label'] + predicted] += 1
    return matrix


def _check_batched_fit(archive, manifest, width, model_key, rows):
    normal = open_model(archive, model_key)
    batched = train(archive, manifest, width)
    if normal.key != batched.key:
        raise RuntimeError('masked training changed the persisted model')
    training = [row for row in rows if row['partition'] == 'train']
    support = Counter((row['signal'], row['label']) for row in training)
    expected = {signal: (support[signal, 0], support[signal, 1])
                for signal in {row['signal'] for row in training}}
    if batched.votes != expected or batched.train_rows != len(training):
        raise RuntimeError('persisted vote bins disagree with the active training rows')
    known_labels = Counter(row['label'] for row in training)
    if batched.fallback != int(known_labels[1] >= known_labels[0]):
        raise RuntimeError('fallback policy disagrees with observed training labels')
