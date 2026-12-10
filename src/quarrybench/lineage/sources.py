"""Confirmed-source components built from undirected provenance receipts.

Receipts are human-confirmations that two samples share one origin.  A single
source can be attested by a chain of several receipts, and the sample ids or
original texts of its members may differ.  The transitive closure over receipt
links is therefore the unit that independence audits have to reason about.
"""
from collections import defaultdict
from fractions import Fraction

from ..archive.contracts import ContractError


class _UnionFind:
    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}

    def find(self, node):
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        # Keep the smallest id as root so closures are insensitive to order.
        if left_root < right_root:
            left_root, right_root = right_root, left_root
        self.parent[left_root] = right_root


def source_components(links):
    """Return ``{source_id: (ordered member ids)}`` for every receipt component.

    Source ids are ``source-01`` style labels assigned by the smallest member
    id, so the same receipt set always produces the same labels.  Samples that
    never appear on a receipt are absent here and are treated as independent
    singleton sources by the audit layer.
    """
    nodes = {endpoint for link in links for endpoint in link.pair}
    finder = _UnionFind(nodes)
    for link in links:
        finder.union(link.left, link.right)
    grouped = defaultdict(list)
    for node in sorted(nodes):
        grouped[finder.find(node)].append(node)
    return {f'source-{index:02d}': tuple(members)
            for index, members in enumerate(sorted(grouped.values(),
                                                   key=lambda members: members[0]), 1)}


def component_lookup(links):
    """Map every documented sample id to its confirmed source id."""
    membership = {}
    for source_id, members in source_components(links).items():
        for member in members:
            membership[member] = source_id
    return membership


def _receipts_by_component(links, sources):
    receipts = defaultdict(list)
    for source_id, members in sources.items():
        member_set = set(members)
        for link in links:
            if link.left in member_set and link.right in member_set:
                receipts[source_id].append(link.as_dict())
    return dict(receipts)


def _require_partition_members(index, keys, partition):
    allowed = {row.key for row in index.values() if row.part == partition}
    unknown = sorted(set(keys).difference(allowed))
    if unknown:
        raise ContractError(f'outside {partition} partition: {", ".join(unknown)}')
    return tuple(sorted(keys))


def resolve_membership(index, train=None, evaluation=None):
    """Validate explicit memberships or fall back to the full partitions."""
    train_keys = [row.key for row in index.values() if row.part == 'train'] if train is None else train
    eval_keys = [row.key for row in index.values() if row.part == 'eval'] if evaluation is None else evaluation
    return (_require_partition_members(index, train_keys, 'train'),
            _require_partition_members(index, eval_keys, 'eval'))


def crossing_components(index, links, train_keys, eval_keys):
    """Confirmed sources that touch both participating partitions."""
    sources = source_components(links)
    receipts = _receipts_by_component(links, sources)
    train, evaluation = set(train_keys), set(eval_keys)
    clashes = []
    for source_id, members in sources.items():
        train_members = sorted(train.intersection(members))
        eval_members = sorted(evaluation.intersection(members))
        if train_members and eval_members:
            clashes.append({'source': source_id, 'members': list(members),
                            'train_rows': train_members, 'eval_rows': eval_members,
                            'receipts': receipts.get(source_id, [])})
    return clashes


def eval_source_groups(index, links, eval_keys):
    """Group evaluation members into independent confirmed sources.

    Documented components contribute one source even when several eval samples
    belong to it; eval rows without receipts are independent singleton sources.
    """
    sources = source_components(links)
    receipts = _receipts_by_component(links, sources)
    lookup = component_lookup(links)
    grouped = []
    for key in eval_keys:
        source_id = lookup.get(key)
        if source_id is None:
            grouped.append({'source': f'singleton:{key}', 'documented': False,
                            'members': (key,), 'receipts': []})
        else:
            members = tuple(member for member in sources[source_id] if member in eval_keys)
            grouped.append({'source': source_id, 'documented': True,
                            'members': members, 'receipts': receipts.get(source_id, [])})
    deduped = {}
    for group in grouped:
        deduped.setdefault(group['source'], group)
    return [deduped[key] for key in sorted(deduped, key=lambda name: deduped[name]['members'][0])]


def build_source_audit(index, links, train_keys=None, eval_keys=None):
    """Pure audit computation reusable by lineage and release services."""
    train_keys, eval_keys = resolve_membership(index, train_keys, eval_keys)
    sources = source_components(links)
    receipts = _receipts_by_component(links, sources)
    train, evaluation = set(train_keys), set(eval_keys)
    components = []
    affected = []
    for source_id, members in sources.items():
        train_members = sorted(train.intersection(members))
        eval_members = sorted(evaluation.intersection(members))
        entry = {'source': source_id, 'members': list(members),
                 'partitions': {'train': train_members, 'eval': eval_members},
                 'receipts': receipts.get(source_id, []),
                 'crossing': bool(train_members and eval_members)}
        components.append(entry)
        if entry['crossing']:
            affected.extend(eval_members)
    lookup = component_lookup(links)
    eval_rows = []
    for key in eval_keys:
        source_id = lookup.get(key)
        documented = source_id is not None
        shared = sorted(train.intersection(sources[source_id])) if documented else []
        eval_rows.append({'id': key, 'documented': documented,
                          'source': source_id or f'singleton:{key}',
                          'train_shared': shared,
                          'affected': bool(shared),
                          'evidence': receipts.get(source_id, []) if documented else []})
    independent_sources = eval_source_groups(index, links, eval_keys)
    undocumented = [row['id'] for row in eval_rows if not row['documented']]
    scope_size = len(eval_keys)
    ratio = Fraction(len(affected), scope_size) if scope_size else Fraction(0)
    return {'components': components,
            'eval_rows': eval_rows,
            'affected_eval': sorted(affected),
            'undocumented_eval': undocumented,
            'independent_eval_sources': len(independent_sources),
            'eval_source_groups': [{'source': group['source'],
                                    'documented': group['documented'],
                                    'members': list(group['members'])}
                                   for group in independent_sources],
            'eval_scope_size': scope_size,
            'affected_ratio': str(ratio),
            'affected_share': f'{float(ratio):.6f}'}
