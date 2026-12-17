"""Value-of-information reporting and threshold selection for Fig. 8."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
THRESHOLDS = np.r_[np.arange(801) / 1000, np.nextafter(.8, np.inf)]


def nearest(cell, target):
    error = (cell.mean_coverage - target).abs()
    candidates = cell[error.le(error.min() + 1e-12)]
    return candidates.sort_values(["mean_payload", "theta"], ascending=[True, False]).iloc[0]


def object_scores(env):
    if env.config["w1"] != .2 or env.config["w2"] != .6:
        raise ValueError("Expected distance and uniqueness weights of 0.2 and 0.6")
    uniqueness = 1.0 - env.co_perception
    uniqueness[~env._has_roi_neighbors] = 0.0
    scores = .2 * env._distance_value + .6 * uniqueness
    if not np.isfinite(scores[env.mask]).all():
        raise ValueError("Non-finite score")
    return scores


def scan_layout(env):
    scores = object_scores(env)
    all_scores = np.sort(scores[env.mask])
    reports = len(all_scores) - np.searchsorted(all_scores, THRESHOLDS, side="left")
    best = np.full(env.total_vehicles, -np.inf)
    received = env.mask & env._success[:, None]
    np.maximum.at(best, env.slot_targets[received], scores[received])
    received_scores = best[env.target_universe]
    received_scores = np.sort(received_scores[np.isfinite(received_scores)])
    covered = len(received_scores) - np.searchsorted(received_scores, THRESHOLDS, side="left")
    coverage, payload = covered / env.total_targets, reports / env.num_agents
    if (abs(coverage[0] - env.all_on_coverage()) > 1e-14 or reports[0] != env.mask.sum()
            or coverage[-1] != 0 or payload[-1] != 0
            or np.any(np.diff(coverage) > 0) or np.any(np.diff(payload) > 0)):
        raise ValueError("Invalid threshold sweep")
    return covered, reports, coverage, payload


def actions(env, theta):
    return env.mask & (object_scores(env) >= theta)


def operating_points():
    raw = pd.read_csv(DATA / "curve_per_layout.csv.gz", float_precision="round_trip")
    keys = ["density", "target", "theta"]
    summary = raw.groupby(keys, as_index=False).agg(
        mean_coverage=("coverage", "mean"), mean_payload=("payload", "mean")
    )
    rows = []
    for (_, target), group in summary.groupby(["density", "target"]):
        rows.append(nearest(group, target))
    points = pd.DataFrame(rows).reset_index(drop=True)
    points["density"] = points.density.astype(np.int64)
    points["mean_coverage_pct"] = points.mean_coverage * 100
    return points


if __name__ == "__main__":
    print(operating_points().to_string(index=False))
