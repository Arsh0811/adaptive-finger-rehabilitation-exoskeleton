"""Turn data/raw/*.json into three linked tables in data/tables/.

Usage: python -m pai.dataset

  trials.csv     one row per trial (ids, source, controller, target, outcome, calibration)
  intervals.csv  one row per command interval (state before, command, bend after, validity)
  samples.csv    every 20 ms sample during each trial

Validity rule for an interval (written down so it is applied the same way every time):
  invalid if the command did not run for the whole interval (stopped early at the target band,
  safety stop, trial ended), if its duration is outside H * (1 ± DURATION_TOLERANCE), if a remote
  decision took longer than MAX_DECISION_LATENCY_MS, or if any sample inside it has a fault flag.
Invalid rows are kept with a reason; they are only left out of training.
"""

import json

import numpy as np
import pandas as pd

from . import config


def as_list(value):
    """Firebase returns objects with keys 0..n as JSON arrays (with nulls for gaps)."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [value[key] for key in sorted(value, key=int)]
    return [item for item in value if item is not None]


def load_samples(raw):
    chunks = as_list(raw.get("samples"))
    if not chunks:
        return pd.DataFrame()
    frame = pd.concat([pd.DataFrame(chunk) for chunk in chunks], ignore_index=True)
    return frame.sort_values("t").reset_index(drop=True)


def load_controller_log(trial_id):
    path = config.CONTROLLER_LOG_DIR / f"{trial_id}.jsonl"
    if not path.exists():
        return {}
    entries = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {entry["k"]: entry for entry in entries}


def interval_validity(interval, h_ms, samples):
    if interval["flags"] & config.IV_STOPPED_EARLY:
        return "stopped_early"
    if interval["flags"] & config.IV_SAFETY_STOP:
        return "safety_stop"
    if interval["flags"] & config.IV_PARTIAL:
        return "partial"
    if abs(interval["duration_ms"] - h_ms) > config.DURATION_TOLERANCE * h_ms:
        return "duration"
    if interval["t_apply_ms"] - interval["t_decide_ms"] > config.MAX_DECISION_LATENCY_MS:
        return "decision_latency"
    if len(samples):
        start = interval["t_apply_ms"]
        inside = samples[(samples["t"] >= start) & (samples["t"] <= start + interval["duration_ms"])]
        if (inside["flags"].astype(int) & config.S_FAULT_MASK).any():
            return "fault"
    return ""


def build():
    paths = sorted(config.RAW_DIR.glob("*.json"))
    if not paths:
        raise SystemExit(f"no raw trials in {config.RAW_DIR} - run python -m pai.cloud first")

    trial_rows, interval_rows, sample_frames = [], [], []
    for path in paths:
        raw = json.loads(path.read_text())
        trial = raw["trial"]
        trial_id = trial["trial_id"]
        calibration = trial.get("calibration", {})
        trial_rows.append({
            **{key: value for key, value in trial.items() if not isinstance(value, dict)},
            "cal_straight": calibration.get("straight"),
            "cal_bent": calibration.get("bent"),
            "cal_version": calibration.get("version"),
        })

        samples = load_samples(raw)
        if len(samples):
            sample_frames.append(samples.assign(trial_id=trial_id))

        log = load_controller_log(trial_id)
        context = {key: trial.get(key) for key in
                   ("trial_id", "session_id", "finger_id", "source", "controller", "role", "model_version",
                    "plan", "target", "direction", "h_ms")}
        for interval in as_list(raw.get("intervals")):
            reason = interval_validity(interval, trial["h_ms"], samples)
            entry = log.get(interval["k"], {})
            interval_rows.append({
                **context,
                **interval,
                "delta_bend": interval["bend_end"] - interval["bend_0"],
                "valid": reason == "",
                "invalid_reason": reason,
                "candidates": json.dumps(entry.get("candidates")) if entry else "",
            })

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(trial_rows)
    intervals = pd.DataFrame(interval_rows)
    samples = pd.concat(sample_frames, ignore_index=True) if sample_frames else pd.DataFrame()
    if len(samples):
        samples = samples[["trial_id"] + [column for column in samples.columns if column != "trial_id"]]
    trials.to_csv(config.TABLES_DIR / "trials.csv", index=False)
    intervals.to_csv(config.TABLES_DIR / "intervals.csv", index=False)
    samples.to_csv(config.TABLES_DIR / "samples.csv", index=False)

    print(f"{len(trials)} trials, {len(intervals)} intervals, {len(samples)} samples -> {config.TABLES_DIR}")
    if len(intervals):
        reasons = intervals.loc[~intervals["valid"], "invalid_reason"].value_counts()
        print(f"valid intervals: {int(intervals['valid'].sum())}; excluded: {reasons.to_dict()}")
        print(trials.groupby(["source", "role", "controller"]).size().rename("trials").to_string())


def load_tables():
    def read(name):
        path = config.TABLES_DIR / f"{name}.csv"
        if not path.exists() or path.stat().st_size <= 1:
            return pd.DataFrame()
        return pd.read_csv(path, keep_default_na=True)

    trials, intervals, samples = read("trials"), read("intervals"), read("samples")
    for frame in (trials, intervals):
        for column in ("model_version", "plan", "invalid_reason", "candidates"):
            if column in frame:
                frame[column] = frame[column].fillna("").astype(str)
    if "pred_delta" in intervals:
        intervals["pred_delta"] = intervals["pred_delta"].astype(float).replace({None: np.nan})
    return trials, intervals, samples


if __name__ == "__main__":
    build()
