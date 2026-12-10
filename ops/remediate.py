#!/usr/bin/env python3
"""Reproducible provenance-independence remediation for QuarryBench releases.

The runner only talks to product entry points (ingest / attach /
independence-audit / issue / run / score / source-score).  It works on any
sample NDJSON and any receipt revision, and is safe to start from a clean
working directory because the package import path is anchored to this file
rather than to the current directory.

Two remediation commitments are supported:

* ``fixed-benchmark`` (default): keep the entire evaluation membership and
  shrink the training cohort until no confirmed source crosses both sides.
* ``reissued-evaluation``: keep every training sample and move the affected
  sources out of the evaluation, signing a new, explicitly reissued scope.

The diagnosis step always runs for *all* supplied receipt versions so the
transitive miss is reproducible before and after the receipt edit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Anchor the package to the repository layout (ops/ sits next to src/) so that
# ``python3 -I ops/remediate.py ...`` works from any working directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from quarrybench.archive.service import Archive  # noqa: E402
from quarrybench.intake.service import ingest, open_dataset, read_ndjson  # noqa: E402
from quarrybench.lineage.service import attach, independence_audit  # noqa: E402
from quarrybench.release.service import diff, issue  # noqa: E402
from quarrybench.scoring.service import open_score, outcomes, run  # noqa: E402
from quarrybench.scoring.source_score import source_equal_report  # noqa: E402


def load_receipts(path):
    with Path(path).open(encoding='utf-8') as stream:
        raw = json.load(stream)
    if not isinstance(raw, list):
        raise SystemExit(f'receipt file {path} must contain a JSON array')
    return raw


def partition_ids(archive, dataset_key, partition):
    return [row.key for row in open_dataset(archive, dataset_key).partition(partition)]


def diagnose(archive, dataset_key, ledgers):
    """Per-revision transitive audits via the product audit entry point."""
    findings = []
    for label, ledger in ledgers.items():
        audit = independence_audit(archive, dataset_key, ledger)
        findings.append({
            'evidence_label': label,
            'lineage': ledger,
            'affected_eval': audit['affected_eval'],
            'affected_ratio': audit['affected_ratio'],
            'affected_share': audit['affected_share'],
            'independent_eval_sources': audit['independent_eval_sources'],
            'undocumented_eval': audit['undocumented_eval'],
            'eval_rows': audit['eval_rows'],
            'components': audit['components'],
            'eval_source_groups': audit['eval_source_groups'],
        })
    return findings


def fixed_benchmark_fields(archive, dataset_key, audit):
    """Drop training members sharing a confirmed source with any eval row."""
    blocked = set()
    for row in audit['eval_rows']:
        blocked.update(row['train_shared'])
    kept = [key for key in partition_ids(archive, dataset_key, 'train') if key not in blocked]
    if not kept:
        raise SystemExit('fixed-benchmark remediation would remove every training sample')
    return {'train': kept, 'require_independence': True,
            'note': 'Fixed benchmark retained; training cohort shrunk to confirmed-source '
                    'independence after the receipt revision.'}


def reissued_fields(archive, dataset_key, audit):
    removed = set(audit['affected_eval'])
    all_eval = partition_ids(archive, dataset_key, 'eval')
    kept = [key for key in all_eval if key not in removed]
    if not kept or len(kept) == len(all_eval):
        raise SystemExit('reissued-evaluation requires a nonempty changed eval scope')
    return {'eval': kept, 'require_independence': True,
            'scope': 'reissued-evaluation',
            'note': 'Reissued evaluation: confirmed-same-source members removed after the '
                    'independence audit.'}


def remediate(root, samples_path, receipt_paths, mode, widths, out_dir):
    archive = Archive(root)
    with Path(samples_path).open(encoding='utf-8') as stream:
        dataset_key = ingest(archive, read_ndjson(stream), 'remediation-corpus')['dataset']

    ledgers = {}
    for label, path in receipt_paths:
        ledgers[label] = attach(archive, dataset_key, load_receipts(path),
                                f'evidence-{label}')['lineage']

    diagnosis = diagnose(archive, dataset_key, ledgers)
    target_label = 'revision' if 'revision' in ledgers else next(reversed(ledgers))
    target_audit = independence_audit(archive, dataset_key, ledgers[target_label])

    # Pre-remediation publication: full training, shows the overstated coverage.
    baseline = issue(archive, dataset_key, ledgers[target_label], {},
                     f'{target_label}-original-manifest')
    baseline_run = run(archive, baseline.key, widths[0], f'{target_label}-original-score')

    if mode == 'fixed-benchmark':
        fields = fixed_benchmark_fields(archive, dataset_key, target_audit)
        commitment = ('Keep the fixed benchmark membership; shrink the training cohort until '
                      'confirmed-source independence holds.')
    else:
        fields = reissued_fields(archive, dataset_key, target_audit)
        commitment = ('Keep training coverage; reissue a smaller, explicitly signed '
                      'evaluation scope.')

    remediated = issue(archive, dataset_key, ledgers[target_label], fields,
                       f'{target_label}-remediated-manifest')
    membership_diff = diff(archive, baseline.key, remediated.key)

    publications = []
    for width in widths:
        verdict = run(archive, remediated.key, width,
                      f'{target_label}-remediated-score-w{width}')
        detail = outcomes(archive, verdict['publication'], 0, 500)
        source_report = source_equal_report(archive, verdict['publication'])
        publications.append({
            'width': width,
            'score': open_score(archive, verdict['publication']),
            'outcome_count': detail['count'],
            'all_active': all(row['active'] for row in detail['outcomes']),
            'padding_in_predictions': any(not row['active'] for row in detail['outcomes']),
            'source_equal': {key: source_report[key] for key in (
                'independent_eval_sources', 'row_accuracy', 'source_equal_accuracy',
                'source_equal_accuracy_decimal', 'equal_weight_per_source')},
            'sources': source_report['sources'],
        })

    result = {
        'mode': mode,
        'commitment': commitment,
        'dataset': dataset_key,
        'receipt_versions': list(ledgers),
        'diagnosis': diagnosis,
        'baseline_publication': {
            'manifest': baseline.key,
            'train': list(baseline.train),
            'eval': list(baseline.evaluation),
            'score': baseline_run,
        },
        'remediated_manifest': remediated.as_dict(),
        'membership_diff': membership_diff,
        'independent_training_members': list(remediated.train),
        'published_eval_members': list(remediated.evaluation),
        'independent_eval_source_count': (remediated.independence or {}
                                          ).get('independent_eval_sources'),
        'runs': publications,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / 'remediation-report.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
                      encoding='utf-8')
    return result, target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='QuarryBench archive directory')
    parser.add_argument('--samples', required=True, type=Path)
    parser.add_argument('--receipt', action='append', nargs=2, metavar=('LABEL', 'PATH'),
                        required=True, help='receipt label and file, repeatable')
    parser.add_argument('--mode', choices=('fixed-benchmark', 'reissued-evaluation'),
                        default='fixed-benchmark')
    parser.add_argument('--width', type=int, nargs='+', default=[1, 5])
    parser.add_argument('--out', type=Path, default=Path('deliverables'))
    args = parser.parse_args(argv)
    result, target = remediate(args.root, args.samples,
                               [(label, path) for label, path in args.receipt],
                               args.mode, args.width, args.out)
    summary = {
        'mode': result['mode'],
        'commitment': result['commitment'],
        'diagnosis': [{'label': item['evidence_label'],
                       'affected_eval': item['affected_eval'],
                       'affected_ratio': item['affected_ratio'],
                       'independent_eval_sources': item['independent_eval_sources']}
                      for item in result['diagnosis']],
        'independent_training_members': result['independent_training_members'],
        'published_eval_members': result['published_eval_members'],
        'independent_eval_source_count': result['independent_eval_source_count'],
        'runs': [{'width': item['width'],
                  'accuracy': item['score']['accuracy'],
                  'confusion': item['score']['confusion'],
                  'scored': item['score']['scored'],
                  'all_active': item['all_active'],
                  'source_equal_accuracy': item['source_equal']['source_equal_accuracy']}
                 for item in result['runs']],
        'report': str(target),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
