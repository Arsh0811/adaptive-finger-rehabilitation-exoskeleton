"""Fit the adaptive-assistance model and write assist_model.h for stroke-trainer-ui.ino.

Usage: python -m pai.assist_model            (after python tools/download_sessions.py)

Predicts the peak bend a patient reaches on a flexion stroke from the training speed:
  peak_bend = intercept + patient_offset + slope * min(speed, knee) + rep_slope * (rep - 1)
The speed effect is shared by all patients and flattens above the knee (faster than that does not
bend the finger further). Each patient's offset is their mean residual shrunk toward 0 by
SHRINK_STROKES, so a patient with few strokes stays close to the population. Unknown patients get
offset 0.

The firmware uses it twice: to choose the lowest start speed predicted to reach the session's
target bend, and to size each rep-by-rep speed step (shortfall / slope).

Scored two ways, against simple baselines:
  known patient   leave one session out (the real use: a returning patient's next session)
  new patient     leave one patient out
"""

import json
import time

import numpy as np
import pandas as pd

from . import config, progress

SOURCE = config.ROOT / "data" / "firebase"
HEADER = config.ROOT / "assist_model.h"
REPORT = config.MODELS_DIR / "assist" / "assist_model.json"
KNEES = (175, 190, 200, 215, 230, 255)
SHRINK_STROKES = 10.0
MIN_SPEED, MAX_SPEED = 150, 255   # firmware MIN_TRAIN_SPEED .. full duty


def load_strokes():
    trials = pd.read_csv(SOURCE / "trials.csv")
    sessions = pd.read_csv(SOURCE / "sessions.csv")[["session_id", "speed"]]
    strokes = trials[(trials["rep"] > 0) & (trials["movement_direction"] == "flexion")].merge(sessions, on="session_id")
    strokes = strokes.dropna(subset=["max_bend", "speed"])
    return strokes.assign(patient_id=strokes["patient_id"].astype(str)).reset_index(drop=True)


class AssistModel:
    def __init__(self, knee):
        self.knee = knee

    def design(self, frame):
        return np.column_stack([np.minimum(frame["speed"], self.knee), frame["rep"] - 1]).astype(float)

    def fit(self, frame):
        x = self.design(frame)
        y = frame["max_bend"].to_numpy(float)
        groups = frame["patient_id"].to_numpy()
        # Within-patient fit: remove each patient's mean so the slopes are not confused with who
        # happened to be run at which speeds.
        xd, yd = x.copy(), y.copy()
        for patient in np.unique(groups):
            rows = groups == patient
            xd[rows] -= x[rows].mean(axis=0)
            yd[rows] -= y[rows].mean()
        self.slope, self.rep_slope = np.linalg.lstsq(xd, yd, rcond=None)[0]
        residual = y - x @ np.array([self.slope, self.rep_slope])
        self.intercept = float(residual.mean())
        self.offsets, self.counts = {}, {}
        for patient in np.unique(groups):
            rows = groups == patient
            n = int(rows.sum())
            self.offsets[patient] = float((residual[rows] - self.intercept).mean() * n / (n + SHRINK_STROKES))
            self.counts[patient] = n
        return self

    def predict(self, frame):
        offsets = frame["patient_id"].map(self.offsets).fillna(0.0).to_numpy()
        return self.intercept + offsets + self.design(frame) @ np.array([self.slope, self.rep_slope])


def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def score(strokes, knee):
    """Returns MAE dicts for known-patient (leave session out) and new-patient (leave patient out)."""
    known = {"population_mean": [], "patient_mean": [], "model": []}
    for session in strokes["session_id"].unique():
        test = strokes["session_id"] == session
        train = strokes[~test]
        if not (train["patient_id"] == strokes.loc[test, "patient_id"].iloc[0]).any():
            continue
        actual = strokes.loc[test, "max_bend"]
        patient_means = train.groupby("patient_id")["max_bend"].mean()
        known["population_mean"].append((actual - train["max_bend"].mean()).abs())
        known["patient_mean"].append((actual - strokes.loc[test, "patient_id"].map(patient_means)).abs())
        known["model"].append((actual - AssistModel(knee).fit(train).predict(strokes[test])).abs())
    new = {"population_mean": [], "model": []}
    for patient in strokes["patient_id"].unique():
        test = strokes["patient_id"] == patient
        train = strokes[~test]
        actual = strokes.loc[test, "max_bend"]
        new["population_mean"].append((actual - train["max_bend"].mean()).abs())
        new["model"].append((actual - AssistModel(knee).fit(train).predict(strokes[test])).abs())
    flatten = lambda parts: {name: float(pd.concat(values).mean()) for name, values in parts.items()}
    return flatten(known), flatten(new)


def recommended_speed(model, patient, target):
    for speed in range(MIN_SPEED, MAX_SPEED + 1, 5):
        frame = pd.DataFrame({"patient_id": [patient], "speed": [speed], "rep": [1]})
        if model.predict(frame)[0] >= target:
            return speed
    return None


def write_header(model, report):
    table = progress.progress_table(model.slope, model.knee, model.rep_slope)
    seed_rows = []
    for patient, group in table.groupby("patient_id"):
        history = list(group["score"])[-progress.PROGRESS_HISTORY:]
        values = ", ".join(f"{v:.1f}f" for v in history)
        seed_rows.append(f'  {{"{patient}", {len(group)}, {group["baseline"].iloc[0]:.1f}f, '
                         f'{group["ability"].iloc[-1]:.1f}f, {len(history)}, {{{values}}}}},')
    seeds = "\n".join(seed_rows)
    rows = "\n".join(f'  {{"{patient}", {model.offsets[patient]:.2f}f, {model.counts[patient]}}},'
                     for patient in sorted(model.offsets))
    HEADER.write_text(f"""#pragma once
// Adaptive-assistance model for stroke-trainer-ui.ino. Generated by `python -m pai.assist_model`
// on {report['created']} - do not edit by hand; re-run it after downloading new sessions.
// Predicted peak flexion bend (%) = ASSIST_INTERCEPT + patient offset
//                                   + ASSIST_SPEED_SLOPE * min(speed, ASSIST_SPEED_KNEE)
//                                   + ASSIST_REP_SLOPE * (rep - 1)
// Trained on {report['strokes']} flexion strokes from {report['patients']} patients. Error on a returning patient's
// next session: {report['known_patient_mae']['model']:.1f} points MAE (patient mean alone: {report['known_patient_mae']['patient_mean']:.1f}).

#include <stdint.h>

const char *ASSIST_MODEL_VERSION = "{report['version']}";
const float ASSIST_INTERCEPT = {model.intercept:.3f}f;
const float ASSIST_SPEED_SLOPE = {model.slope:.5f}f;  // bend points per duty step below the knee
const uint8_t ASSIST_SPEED_KNEE = {model.knee};
const float ASSIST_REP_SLOPE = {model.rep_slope:.3f}f;
const float ASSIST_MODEL_MAE = {report['known_patient_mae']['model']:.2f}f;

struct AssistPatient
{{
  const char *id;
  float offset;      // bend points above (+) or below (-) the population
  uint16_t strokes;  // flexion strokes the offset is based on
}};
const AssistPatient ASSIST_PATIENTS[] = {{
{rows}
}};
const uint8_t ASSIST_PATIENT_COUNT = sizeof ASSIST_PATIENTS / sizeof ASSIST_PATIENTS[0];

// Progress across sessions (pai/progress.py runs the same calculation on the uploaded sessions).
// Session ability = mean speed-adjusted peak flexion bend; the score follows it by PROGRESS_ALPHA of
// the gap per session, at most PROGRESS_MAX_STEP points, so one session never jumps by more than that.
const uint8_t PROGRESS_REF_SPEED = {progress.PROGRESS_REF_SPEED};
const uint8_t PROGRESS_MIN_STROKES = {progress.PROGRESS_MIN_STROKES};
const float PROGRESS_ALPHA = {progress.PROGRESS_ALPHA}f;
const float PROGRESS_MAX_STEP = {progress.PROGRESS_MAX_STEP}f;
const uint8_t PROGRESS_HISTORY = {progress.PROGRESS_HISTORY};

// Each known patient's record from the uploaded sessions; the device starts from it unless it has
// counted more sessions itself. history = the latest scores, oldest first.
struct ProgressSeed
{{
  const char *id;
  uint16_t sessions;
  float baseline;
  float lastAbility;
  uint8_t count;
  float history[{progress.PROGRESS_HISTORY}];
}};
const ProgressSeed PROGRESS_SEEDS[] = {{
{seeds}
}};
const uint8_t PROGRESS_SEED_COUNT = sizeof PROGRESS_SEEDS / sizeof PROGRESS_SEEDS[0];
""")


def main():
    strokes = load_strokes()
    if strokes["patient_id"].nunique() < 3:
        raise SystemExit("need flexion strokes from at least 3 patients - run tools/download_sessions.py")

    results = {knee: score(strokes, knee) for knee in KNEES}
    knee = min(KNEES, key=lambda k: results[k][0]["model"])
    known, new = results[knee]
    model = AssistModel(knee).fit(strokes)

    print(f"{len(strokes)} flexion strokes, {strokes['patient_id'].nunique()} patients, "
          f"{strokes['session_id'].nunique()} sessions")
    print("knee search (known-patient MAE): " + ", ".join(f"{k}: {results[k][0]['model']:.2f}" for k in KNEES))
    print(f"\npeak flexion bend, MAE in bend points (knee {knee}):")
    print(f"  returning patient, next session:  population mean {known['population_mean']:.2f}  "
          f"patient mean {known['patient_mean']:.2f}  model {known['model']:.2f}")
    print(f"  new patient:                      population mean {new['population_mean']:.2f}  model {new['model']:.2f}")
    print(f"\nslope {model.slope:.4f} bend points per duty step up to {knee} "
          f"(= {model.slope * (knee - MIN_SPEED):.1f} points from speed {MIN_SPEED} to {knee}); "
          f"rep slope {model.rep_slope:.2f} per rep")
    if model.slope <= 0:
        print("WARNING: speed does not raise the peak bend in this data - the firmware falls back to fixed steps")

    report = {
        "version": time.strftime("assist-%Y%m%d-%H%M"),
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "strokes": int(len(strokes)),
        "patients": int(strokes["patient_id"].nunique()),
        "sessions": int(strokes["session_id"].nunique()),
        "knee": knee,
        "intercept": model.intercept,
        "speed_slope": float(model.slope),
        "rep_slope": float(model.rep_slope),
        "patient_offsets": model.offsets,
        "patient_strokes": model.counts,
        "known_patient_mae": known,
        "new_patient_mae": new,
        "knee_search": {str(k): {"known": v[0], "new": v[1]} for k, v in results.items()},
        "recommended_speed_for_80pct": {p: recommended_speed(model, p, 80.0) for p in sorted(model.offsets)},
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    write_header(model, report)
    print("\nstart speed for an 80% target: " + ", ".join(
        f"{p} {s if s else '>255'}" for p, s in report["recommended_speed_for_80pct"].items()))
    print(f"\nwrote {HEADER.name} (compile it into stroke-trainer-ui.ino) and {REPORT}")


if __name__ == "__main__":
    main()
