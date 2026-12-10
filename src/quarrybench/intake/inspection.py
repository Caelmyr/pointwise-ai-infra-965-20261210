from collections import Counter, defaultdict

from ..archive.contracts import ContractError, digest
from .contracts import PARTITIONS, Row


def normalize(raw):
    if not isinstance(raw, list) or not raw:
        raise ContractError('dataset must contain a nonempty list of rows')
    by_id = {}
    for fields in raw:
        row = Row.read(fields)
        if row.key in by_id:
            raise ContractError(f'duplicate sample id {row.key}')
        by_id[row.key] = row
    if {row.part for row in by_id.values()} != set(PARTITIONS):
        raise ContractError('dataset requires rows in both train and eval')
    return tuple(by_id[key] for key in sorted(by_id))


def inventory(rows):
    labels = {part: Counter({0: 0, 1: 0}) for part in PARTITIONS}
    fingerprints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        labels[row.part][row.label] += 1
        signature = digest(row.content.encode('utf-8'))
        fingerprints[signature][row.part].append(row.key)
    duplicates = []
    for signature, by_part in sorted(fingerprints.items()):
        if len(by_part) == len(PARTITIONS):
            duplicates.append({'content_id': signature,
                               **{part: by_part[part] for part in PARTITIONS}})
    return {
        'partitions': {part: {'rows': sum(labels[part].values()),
                              'labels': {str(key): count for key, count in labels[part].items()}}
                       for part in PARTITIONS},
        'cross_content': duplicates,
        'unique_content': len(fingerprints),
        'cross_eval_rows': sum(len(item['eval']) for item in duplicates),
    }


def feature_support(rows):
    by_signal = {}
    for row in rows:
        bins = by_signal.setdefault(row.signal, {part: [0, 0] for part in PARTITIONS})
        bins[row.part][row.label] += 1
    eval_only, train_only, common = [], [], []
    for signal, bins in sorted(by_signal.items()):
        has_train = any(bins['train'])
        has_eval = any(bins['eval'])
        if has_train and has_eval:
            common.append(signal)
        elif has_train:
            train_only.append(signal)
        else:
            eval_only.append(signal)
    return {'eval_only': eval_only, 'train_only': train_only, 'common': common,
            'frequencies': [{'signal': key, **by_signal[key]} for key in sorted(by_signal)]}


def row_changes(before, after):
    old = before.index()
    new = after.index()
    result = {'removed': sorted(old.keys() - new.keys()), 'added': sorted(new.keys() - old.keys()),
              'moved': [], 'relabeled': [], 'content_changed': [], 'signal_changed': []}
    for key in sorted(old.keys() & new.keys()):
        first, second = old[key], new[key]
        if first.part != second.part:
            result['moved'].append(key)
        if first.label != second.label:
            result['relabeled'].append(key)
        if first.content != second.content:
            result['content_changed'].append(key)
        if first.signal != second.signal:
            result['signal_changed'].append(key)
    return result
