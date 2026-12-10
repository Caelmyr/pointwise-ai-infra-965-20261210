from collections import Counter, defaultdict

from ..archive.contracts import ContractError
from .contracts import Link


def normalized_links(raw, sample_index):
    if not isinstance(raw, list):
        raise ContractError('evidence must be a list')
    receipts = {}
    for entry in raw:
        link = Link.read(entry)
        if any(endpoint not in sample_index for endpoint in link.pair):
            raise ContractError(f'unknown sample in receipt {link.receipt}')
        if link.receipt in receipts and receipts[link.receipt] != link:
            raise ContractError(f'contradictory receipt {link.receipt}')
        receipts[link.receipt] = link
    return tuple(sorted(receipts.values()))


def direct_census(links, sample_index):
    receipts_by_pair = defaultdict(list)
    for link in links:
        receipts_by_pair[link.pair].append(link.receipt)
    within = Counter({'train': 0, 'eval': 0})
    crossing = []
    for (left, right), receipts in sorted(receipts_by_pair.items()):
        first, second = sample_index[left], sample_index[right]
        if first.part == second.part:
            within[first.part] += 1
        else:
            train, evaluation = (first, second) if first.part == 'train' else (second, first)
            crossing.append({'train': train.key, 'eval': evaluation.key, 'receipts': receipts})
    return {'receipt_count': len(links), 'unique_pairs': len(receipts_by_pair),
            'same_partition_pairs': dict(within), 'crossing_pairs': crossing,
            'direct_eval_rows': sorted({item['eval'] for item in crossing})}


def coverage(links, sample_index):
    seen = defaultdict(set)
    relation_counts = Counter()
    for link in links:
        relation_counts[link.relation] += 1
        for endpoint in link.pair:
            seen[sample_index[endpoint].part].add(endpoint)
    partition_sizes = Counter(row.part for row in sample_index.values())
    return {'observed_relations': dict(sorted(relation_counts.items())),
            'support': {part: {'documented': len(seen[part]),
                               'undocumented': partition_sizes[part] - len(seen[part])}
                        for part in sorted(partition_sizes)}}


def receipt_changes(before, after):
    left = {link.receipt: link for link in before.links}
    right = {link.receipt: link for link in after.links}
    altered = sorted(name for name in left.keys() & right.keys() if left[name] != right[name])
    return {'added': [right[name].as_dict() for name in sorted(right.keys() - left.keys())],
            'removed': [left[name].as_dict() for name in sorted(left.keys() - right.keys())],
            'changed': [{'before': left[name].as_dict(), 'after': right[name].as_dict()}
                        for name in altered]}
