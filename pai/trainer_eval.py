"""Compare the stroke trainer's controllers (Fixed / Feedback / Model / Explore) on held-out sessions.

Usage: python -m pai.trainer_eval [--all-sessions] [--source-dir data/controller]
       (download first: python tools/download_sessions.py --all --out data/controller,
        or python -m pai.pipeline board, which also does it)

Uses the per-stroke results the firmware uploads with every trial: tracking_error_6s (mean
|target - bend| over the first 6 s, the primary outcome), target_hit, time_to_target_ms, overshoot and
the mean applied duty. Only sessions recorded as "Held-out test session" count unless --all-sessions
is given, and only reps (not the move to the start position) that ran to the end. 95% intervals are
bootstrap intervals over strokes; with few sessions, also look at the results per session.
"""

import argparse
import time

import numpy as np
import pandas as pd

from . import config

ORDER = ["fixed", "feedback", "model", "explore"]


def bootstrap_mean(values, reps=2000, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(reps, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(strokes):
    rows = []
    for (direction, controller), group in strokes.groupby(["movement_direction", "controller"]):
        low, high = bootstrap_mean(group["tracking_error_6s"])
        hits = group[group["target_hit"]]
        rows.append({
            "direction": direction,
            "controller": controller,
            "sessions": group["session_id"].nunique(),
            "strokes": len(group),
            "reached_pct": 100 * group["target_hit"].mean(),
            "tracking_error": group["tracking_error_6s"].mean(),
            "ci_low": low,
            "ci_high": high,
            "time_to_target_s": hits["time_to_target_ms"].mean() / 1000 if len(hits) else float("nan"),
            "overshoot": group["overshoot"].mean(),
            "mean_duty": group["actuator_1_pwm"].mean(),
        })
    table = pd.DataFrame(rows)
    table["order"] = table["controller"].map({name: i for i, name in enumerate(ORDER)})
    return table.sort_values(["direction", "order"]).drop(columns="order")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", default="data/controller")
    parser.add_argument("--all-sessions", action="store_true", help="include sessions not marked as test")
    args = parser.parse_args()

    source = config.ROOT / args.source_dir
    sessions = pd.read_csv(source / "sessions.csv")
    trials = pd.read_csv(source / "trials.csv")
    if "controller" not in trials or "tracking_error_6s" not in trials:
        raise SystemExit("no controller results yet - record sessions with firmware stroke-trainer-ui-v6")
    if "session_role" not in sessions:
        sessions["session_role"] = "data"
    chosen = sessions if args.all_sessions else sessions[sessions["session_role"] == "test"]
    strokes = trials[trials["session_id"].isin(chosen["session_id"]) & trials["controller"].notna()]
    strokes = strokes[(strokes["rep"] > 0) & strokes["reached"].astype(bool)].copy()
    if strokes.empty:
        raise SystemExit("no strokes in held-out test sessions - tick 'Held-out test session' on the page, "
                         "or pass --all-sessions")
    strokes["target_hit"] = strokes["target_hit"].astype(bool)

    table = summarise(strokes)
    which = "all sessions" if args.all_sessions else "held-out test sessions"
    print(f"{len(strokes)} strokes from {strokes['session_id'].nunique()} {which}\n")
    for direction, part in table.groupby("direction", sort=False):
        print(f"## {direction}")
        print(f"{'controller':10} {'sessions':>8} {'strokes':>7} {'reached':>8} {'tracking error (95% CI)':>26} "
              f"{'time to target':>15} {'overshoot':>9} {'duty':>5}")
        for row in part.itertuples():
            print(f"{row.controller:10} {row.sessions:8d} {row.strokes:7d} {row.reached_pct:7.0f}% "
                  f"{row.tracking_error:9.1f} ({row.ci_low:5.1f} to {row.ci_high:5.1f})"
                  f"{row.time_to_target_s:14.2f}s {row.overshoot:9.1f} {row.mean_duty:5.0f}")
        fixed = strokes[(strokes["movement_direction"] == direction) & (strokes["controller"] == "fixed")]
        model = strokes[(strokes["movement_direction"] == direction) & (strokes["controller"] == "model")]
        if len(fixed) > 1 and len(model) > 1:
            rng = np.random.default_rng(1)
            diffs = [rng.choice(fixed["tracking_error_6s"], len(fixed)).mean() -
                     rng.choice(model["tracking_error_6s"], len(model)).mean() for _ in range(2000)]
            gap = fixed["tracking_error_6s"].mean() - model["tracking_error_6s"].mean()
            print(f"model vs fixed: tracking error {gap:+.1f} points lower with the model "
                  f"(95% CI {np.percentile(diffs, 2.5):+.1f} to {np.percentile(diffs, 97.5):+.1f})")
        print()

    out = config.RESULTS_DIR / f"trainer-eval-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "controllers.csv", index=False)
    strokes.to_csv(out / "strokes.csv", index=False)
    print(f"tables in {out}")


if __name__ == "__main__":
    main()
