"""Turn stroke-trainer sessions (tools/download_sessions.py) into pai training tables.

Usage: PAI_DATA_DIR=data/trainer python -m pai.trainer_import [--h 300] [--val-patients 4]
Then:  PAI_DATA_DIR=data/trainer python -m pai.train --name trainer-rf --source stroke_trainer

Reads data/firebase/samples.csv (10 Hz) and writes trials.csv, intervals.csv and splits.json in
PAI_DATA_DIR, in the same form pai.dataset produces from pai-collector.ino, so pai.train runs
unchanged. Conversion to the collector's conventions:
  pwm      signed command: + when actuator X extends (the flexion stroke, UP_IS_FLEXION), - when it
           retracts, 0 while stopped. Duty is what the driver actually got (start kick / boost included).
  enc1/2   raw encoder counts = -travel (the collector logs counts, the trainer logs travel).
  bend     bend_percent clamped to 0-100 like the collector (no extra filtering).
An interval starts at every sample that has 400 ms of history and H ms of future in the same
session. It is valid only when the sample spacing is regular and the command keeps the same sign
for the whole interval (so arrivals at a limit, reversals and starts are left out, like the
collector's stopped_early / partial intervals). Splits are by whole patient (by whole session when
there are too few patients, e.g. one artificial finger).

Controller sessions (summary "controller" feedback / model / explore, firmware v6+) change the duty
every 300 ms and mark each change in the samples' "decision" column. Their intervals start only at
those decisions and are valid only if the duty stays the same for the whole interval. Sessions
recorded with session_role "test" get role "eval": kept out of training, used by pai.trainer_eval.
"""

import argparse
import json
import random

import numpy as np
import pandas as pd

from . import config

SOURCE = "stroke_trainer"
STEP_MS = 100
SPACING_TOLERANCE_MS = 30


def session_intervals(frame, h_steps, session, controller="fixed", role="data"):
    frame = frame.sort_values("t_ms").reset_index(drop=True)
    decided = controller != "fixed" and "decision" in frame and frame["decision"].notna().any()
    decision = frame["decision"].fillna(0).to_numpy() if decided else None
    t = frame["t_ms"].to_numpy()
    bend = frame["bend_percent"].clip(0, 100).to_numpy()
    enc1 = -frame["encoder_1"].to_numpy()
    enc2 = -frame["encoder_2"].to_numpy()
    pwm = (frame["actuator_1_pwm"] * frame["actuator_1_direction"]).to_numpy()
    rows = []
    for i in range(4, len(frame) - h_steps):
        if decided and not decision[i]:
            continue
        window = t[i - 4:i + h_steps + 1]
        regular = np.all(np.abs(np.diff(window) - STEP_MS) <= SPACING_TOLERANCE_MS)
        command = pwm[i:i + h_steps]
        signs = np.sign(command)
        if not regular:
            reason = "spacing"
        elif signs[0] == 0 or np.any(signs != signs[0]):
            reason = "stopped_early" if signs[0] != 0 else "stopped"
        elif decided and np.any(command != command[0]):
            reason = "partial"
        else:
            reason = ""
        rows.append({
            "trial_id": f"{session}-{int(frame['trial_id'][i])}",
            "session_id": session,
            "finger_id": frame["patient_id"][i],
            "source": SOURCE,
            "controller": controller,
            "role": role,
            "h_ms": h_steps * STEP_MS,
            "k": i,
            "t_apply_ms": int(t[i]),
            "duration_ms": int(t[i + h_steps] - t[i]),
            **{f"bend_{lag}": bend[i - lag // STEP_MS] for lag in config.LAGS_MS},
            **{f"enc1_{lag}": enc1[i - lag // STEP_MS] for lag in config.LAGS_MS},
            **{f"enc2_{lag}": enc2[i - lag // STEP_MS] for lag in config.LAGS_MS},
            "prev_pwm": int(pwm[i - 1]),
            "proposed_pwm": int(round(command.mean())),
            "applied_pwm": int(round(command.mean())),
            "bend_end": bend[i + h_steps],
            "delta_bend": bend[i + h_steps] - bend[i],
            "valid": reason == "",
            "invalid_reason": reason,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h", type=int, default=300, help="interval H in ms, a multiple of 100 (run_plan default 300)")
    parser.add_argument("--val-patients", type=int, default=4, help="whole patients held out for validation")
    parser.add_argument("--source-dir", default="data/firebase", help="output folder of tools/download_sessions.py")
    args = parser.parse_args()
    if args.h % STEP_MS:
        raise SystemExit("--h must be a multiple of 100 ms (the trainer records at 10 Hz)")

    source = config.ROOT / args.source_dir
    samples = pd.read_csv(source / "samples.csv", low_memory=False)
    sessions = pd.read_csv(source / "sessions.csv")
    for column, default in (("controller", "fixed"), ("session_role", "data")):
        if column not in sessions:
            sessions[column] = default
        sessions[column] = sessions[column].fillna(default)
    controllers = dict(zip(sessions["session_id"], sessions["controller"]))
    roles = {sid: "eval" if role == "test" else "data" for sid, role in zip(sessions["session_id"], sessions["session_role"])}

    intervals = pd.DataFrame([row for session, frame in samples.groupby("session_id")
                              for row in session_intervals(frame, args.h // STEP_MS, session,
                                                           controllers.get(session, "fixed"), roles.get(session, "data"))])
    trials = intervals.groupby("trial_id").first()[["session_id", "finger_id", "source", "controller", "role", "h_ms"]]
    trials = trials.reset_index().merge(
        sessions[["session_id", "firmware", "speed", "flex_calibration_straight", "flex_calibration_bent"]],
        on="session_id", how="left").rename(columns={"flex_calibration_straight": "cal_straight",
                                                     "flex_calibration_bent": "cal_bent"})
    trials["cal_version"] = np.nan

    test = sorted(intervals.loc[intervals["role"] == "eval", "session_id"].unique())
    usable = intervals[intervals["role"] != "eval"]
    patients = sorted(usable["finger_id"].unique())
    if len(patients) > args.val_patients:
        val_patients = sorted(random.Random(0).sample(patients, args.val_patients))
        by_patient = usable.groupby("finger_id")["session_id"].unique()
        train = sorted(s for p in patients if p not in val_patients for s in by_patient[p])
        val = sorted(s for p in val_patients for s in by_patient[p])
    else:
        # Too few patients / fingers to hold whole ones out: the latest quarter of the sessions validates.
        val_patients = []
        ordered = sorted(usable["session_id"].unique())
        val = ordered[-max(1, len(ordered) // 4):] if len(ordered) > 1 else []
        train = [s for s in ordered if s not in val]
    splits = {"train": train, "val": val, "test": test, "val_patients": val_patients}

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    trials.to_csv(config.TABLES_DIR / "trials.csv", index=False)
    intervals.to_csv(config.TABLES_DIR / "intervals.csv", index=False)
    pd.DataFrame().to_csv(config.TABLES_DIR / "samples.csv", index=False)
    config.SPLITS_FILE.write_text(json.dumps(splits, indent=2))

    print(f"{len(intervals)} intervals (H={args.h} ms) from {len(trials)} trials / "
          f"{intervals['session_id'].nunique()} sessions / {len(patients)} patients -> {config.TABLES_DIR}")
    print(f"valid: {int(intervals['valid'].sum())}; excluded: "
          f"{intervals.loc[~intervals['valid'], 'invalid_reason'].value_counts().to_dict()}")
    print(f"validation: {', '.join(val_patients) if val_patients else f'{len(val)} latest sessions'}; "
          f"held-out test sessions: {len(test)}")


if __name__ == "__main__":
    main()
