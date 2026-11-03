"""Regression correlations with explicit finite-pair and constant-group handling."""

import numpy as np
import pandas as pd
from scipy import stats


def regression_metrics(
    frame, *, target: str, prediction: str, group_by: list[str], metrics: list[str]
):
    def evaluate(part):
        truth = part[target].to_numpy(dtype=float)
        predicted = part[prediction].to_numpy(dtype=float)
        valid = np.isfinite(truth) & np.isfinite(predicted)
        truth, predicted = truth[valid], predicted[valid]
        result = {
            "n_total": len(part),
            "n_evaluated": len(truth),
            "n_excluded": int((~valid).sum()),
        }
        reason = None
        if len(truth) < 3:
            reason = "fewer than three finite pairs"
        elif np.ptp(truth) == 0 or np.ptp(predicted) == 0:
            reason = "constant target or prediction"
        for metric in metrics:
            function = {"pearson": stats.pearsonr, "spearman": stats.spearmanr}[metric]
            value = None if reason else float(function(truth, predicted).statistic)
            result[metric] = value if value is not None and np.isfinite(value) else None
        if reason:
            result["undefined_reason"] = reason
        return result

    groups = []
    if group_by:
        for keys, part in frame.groupby(group_by, sort=True, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            groups.append(
                {
                    "group": {
                        name: None if pd.isna(value) else str(value)
                        for name, value in zip(group_by, keys, strict=True)
                    },
                    **evaluate(part),
                }
            )
    macro = {}
    for metric in metrics:
        values = [group[metric] for group in groups if group[metric] is not None]
        macro[metric] = float(np.mean(values)) if values else None
        macro[f"{metric}_n_groups"] = len(values)
    return {
        "target_column": target,
        "prediction_column": prediction,
        "group_by": group_by,
        "overall": evaluate(frame),
        "macro_mean": macro,
        "groups": groups,
    }
