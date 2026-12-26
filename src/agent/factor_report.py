"""Descriptive factor variation; thresholds are scales, not significance tests."""
import numpy as np

from .factor_config import FACTOR_NAMES


def distribution(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(count=0, mean=None, std=None, min=None, median=None, p90=None, max=None)
    return dict(count=int(len(x)), mean=float(x.mean()), std=float(x.std()),
                min=float(x.min()), median=float(np.median(x)),
                p90=float(np.quantile(x, .9)), max=float(x.max()))


def factor_variation(records, names=FACTOR_NAMES):
    comparisons = [r for r in records if len(r.get('factor_scores', [])) >= 2]
    rows, centered = [], []
    if comparisons:
        centered = np.concatenate([np.asarray(r['factor_scores'], dtype=float)
                                   - np.asarray(r['factor_scores'], dtype=float).mean(0)
                                   for r in comparisons])
    for k, name in enumerate(names):
        values = [float(f[k]) for r in records for f in r.get('factor_scores', [])]
        spans = [float(np.ptp(np.asarray(r['factor_scores'], dtype=float)[:, k]))
                 for r in comparisons]
        summary = distribution(values)
        variation = distribution(spans)
        row = dict(factor=name, candidate_count=summary['count'],
                   score_mean=summary['mean'], score_std=summary['std'],
                   multi_candidate_decisions=len(spans), span_mean=variation['mean'],
                   span_median=variation['median'], span_p90=variation['p90'],
                   span_max=variation['max'])
        for threshold in (0.0001, 0.001, 0.01):
            row['fraction_span_below_' + str(threshold)] = (
                float(np.mean(np.asarray(spans) < threshold)) if spans else None)
        rows.append(row)
    correlations = {}
    if len(centered) and len(names) == 3:
        for k in (0, 1):
            value = None
            if np.std(centered[:, k]) > 1e-12 and np.std(centered[:, 2]) > 1e-12:
                value = float(np.corrcoef(centered[:, k], centered[:, 2])[0, 1])
            correlations['F3_vs_F%d_within_decision' % (k + 1)] = value
    return dict(decisions=len(records), multi_candidate_decisions=len(comparisons),
                pretrained_old_recent_rel=distribution([r['PretrainedOldRecentRel'] for r in records
                                                        if r.get('PretrainedOldRecentRel') is not None]),
                factors=rows, correlations=correlations,
                note='Spans exclude missing/single candidates; thresholds do not prove usefulness or significance')
