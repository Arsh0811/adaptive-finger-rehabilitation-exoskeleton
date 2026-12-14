"""Train and compare movement predictors: zero change, linear regression, random forest.

Usage: python -m pai.train [--name rf-v1] [--choose best|rf|linear] [--source artificial]

Predicts bend change over one command interval H from the state before it and the command.
Data are split by whole session (data/splits.json if present), so no movement is in two groups.
Trials with role "eval" (the final comparison) and "dev" are never used here.
"""

import argparse
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .dataset import load_tables
from .features import FEATURE_NAMES, build_features


class ZeroChange:
    """Baseline: predicts that the bend will not change."""

    def fit(self, features, target):
        return self

    def predict(self, features):
        return np.zeros(len(features))


def make_models():
    return {
        "zero": ZeroChange(),
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        # Kept small so it can later be exported to C for the ESP32.
        "rf": RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=3, random_state=0, n_jobs=-1),
    }


def split_sessions(data):
    """Returns (train_mask, val_mask, description)."""
    if config.SPLITS_FILE.exists():
        splits = json.loads(config.SPLITS_FILE.read_text())
        train = data["session_id"].isin(splits.get("train", []))
        val = data["session_id"].isin(splits.get("val", []))
        return train, val, f"sessions from {config.SPLITS_FILE.name}"

    sessions = sorted(data["session_id"].unique())
    if len(sessions) >= 3:
        val_sessions = sessions[-max(1, len(sessions) // 4):]
        val = data["session_id"].isin(val_sessions)
        return ~val, val, f"automatic: last sessions {val_sessions} for validation"

    print("WARNING: fewer than 3 sessions - splitting by whole trial instead. Record more sessions.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train_index, val_index = next(splitter.split(data, groups=data["trial_id"]))
    train = pd.Series(False, index=data.index)
    train.iloc[train_index] = True
    return train, ~train, "automatic: 25% of trials for validation (grouped by trial)"


def metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
        "n": int(len(actual)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=time.strftime("rf-%Y%m%d-%H%M"))
    parser.add_argument("--choose", default="best", choices=["best", "rf", "linear"])
    parser.add_argument("--source", default="artificial", help="artificial, own_finger, simulated or all")
    args = parser.parse_args()

    trials, intervals, _ = load_tables()
    if intervals.empty:
        raise SystemExit("no intervals - run python -m pai.dataset first")
    data = intervals[intervals["valid"].astype(bool) & intervals["role"].isin(config.TRAINING_ROLES)]
    if args.source != "all":
        data = data[data["source"] == args.source]
    if config.SPLITS_FILE.exists():
        test_sessions = json.loads(config.SPLITS_FILE.read_text()).get("test", [])
        data = data[~data["session_id"].isin(test_sessions)]
    data = data.reset_index(drop=True)
    if len(data) < 30:
        raise SystemExit(f"only {len(data)} usable intervals - collect more data first")

    train_mask, val_mask, split_note = split_sessions(data)
    features = build_features(data.assign(pwm=data["applied_pwm"]))
    target = data["delta_bend"].to_numpy()
    print(f"{len(data)} intervals from {data['trial_id'].nunique()} trials / {data['session_id'].nunique()} sessions")
    print(f"split: {split_note} -> train {int(train_mask.sum())}, validation {int(val_mask.sum())}")

    results, fitted = {}, {}
    for name, model in make_models().items():
        model.fit(features[train_mask], target[train_mask])
        predicted = model.predict(features[val_mask])
        actual = target[val_mask]
        direction = np.sign(data.loc[val_mask, "applied_pwm"].to_numpy())
        results[name] = {
            "validation": metrics(actual, predicted),
            "validation_flex_cmd": metrics(actual[direction > 0], predicted[direction > 0]) if (direction > 0).any() else None,
            "validation_extend_cmd": metrics(actual[direction < 0], predicted[direction < 0]) if (direction < 0).any() else None,
            "train": metrics(target[train_mask], model.predict(features[train_mask])),
        }
        fitted[name] = model

    print("\nvalidation (bend change over H, percentage points):")
    print(f"{'model':8} {'MAE':>7} {'RMSE':>7} {'R2':>7}")
    for name, result in results.items():
        validation = result["validation"]
        print(f"{name:8} {validation['mae']:7.3f} {validation['rmse']:7.3f} {validation['r2']:7.3f}")

    chosen = args.choose
    if chosen == "best":
        chosen = min(("linear", "rf"), key=lambda name: results[name]["validation"]["mae"])
    print(f"\nsaving '{chosen}' as {args.name}")

    model_dir = config.MODELS_DIR / args.name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[chosen], model_dir / "model.joblib")
    used_trials = trials[trials["trial_id"].isin(data["trial_id"])]
    meta = {
        "name": args.name,
        "model_type": chosen,
        "feature_names": FEATURE_NAMES,
        "target": "bend_end - bend_0 over one command interval (percentage points)",
        "h_ms": sorted(int(value) for value in data["h_ms"].unique()),
        "source": args.source,
        "split": split_note,
        "train_sessions": sorted(data.loc[train_mask, "session_id"].unique()),
        "validation_sessions": sorted(data.loc[val_mask, "session_id"].unique()),
        "train_trials": sorted(data.loc[train_mask, "trial_id"].unique()),
        "validation_trials": sorted(data.loc[val_mask, "trial_id"].unique()),
        "firmware": sorted(used_trials["firmware"].astype(str).unique()),
        "calibration_versions": sorted(int(value) for value in used_trials["cal_version"].dropna().unique()),
        "metrics": results,
        "candidate_pwms": config.CANDIDATE_PWMS,
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (config.MODELS_DIR / "LATEST").write_text(args.name)
    if len(meta["h_ms"]) > 1:
        print(f"WARNING: training data mixes interval lengths {meta['h_ms']} - use one H per model")
    print(f"model + meta.json in {model_dir}")


if __name__ == "__main__":
    main()
