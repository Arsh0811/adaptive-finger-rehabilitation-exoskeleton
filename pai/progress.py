"""Patient progress across sessions - the same calculation the firmware runs after each session.

Usage: python -m pai.progress        (prints every patient's progress; pai.assist_model also calls it)

1. Session ability = mean over the session's completed flexion strokes of the speed-adjusted peak
   bend: peak - slope * (min(speed, knee) - PROGRESS_REF_SPEED) - rep_slope * (rep - 1), with the
   slopes from the assist model. It is the bend the patient would show at the lowest training
   speed on a first rep, so a session run faster (more assistance) does not count as progress.
   Sessions with fewer than PROGRESS_MIN_STROKES such strokes are skipped.
2. Progress score: the first counted session sets the baseline; each later one moves the score
   PROGRESS_ALPHA of the way toward that session's ability, but by at most PROGRESS_MAX_STEP bend
   points. Recovery after a stroke takes many sessions, and one stroke's peak varies by about
   +-8 points, so a single good or bad day must not show as a large jump.
3. Progress = score - baseline (bend points; shown in the UI as %).
"""

import json

import pandas as pd

from . import config

PROGRESS_REF_SPEED = 150     # firmware MIN_TRAIN_SPEED
PROGRESS_MIN_STROKES = 3
PROGRESS_ALPHA = 0.3
PROGRESS_MAX_STEP = 2.0
PROGRESS_HISTORY = 12        # scores kept per patient on the device


def session_abilities(slope, knee, rep_slope):
    source = config.ROOT / "data" / "firebase"
    trials = pd.read_csv(source / "trials.csv")
    sessions = pd.read_csv(source / "sessions.csv")[["session_id", "speed", "started_at_ms"]]
    strokes = trials[(trials["rep"] > 0) & (trials["movement_direction"] == "flexion") & trials["reached"]]
    strokes = strokes.merge(sessions, on="session_id")
    strokes = strokes.assign(adjusted=strokes["max_bend"]
                             - slope * (strokes["speed"].clip(upper=knee) - PROGRESS_REF_SPEED)
                             - rep_slope * (strokes["rep"] - 1))
    table = (strokes.groupby(["patient_id", "session_id", "started_at_ms"])
             .agg(ability=("adjusted", "mean"), strokes=("adjusted", "size"), speed=("speed", "first"),
                  raw_peak=("max_bend", "mean"))
             .reset_index())
    table = table[table["strokes"] >= PROGRESS_MIN_STROKES]
    return table.sort_values(["patient_id", "started_at_ms"]).reset_index(drop=True)


def update_score(score, ability):
    if score is None:
        return ability
    step = PROGRESS_ALPHA * (ability - score)
    return score + max(-PROGRESS_MAX_STEP, min(PROGRESS_MAX_STEP, step))


def progress_table(slope, knee, rep_slope):
    """Per patient-session rows with the running score and progress since the baseline."""
    table = session_abilities(slope, knee, rep_slope)
    scores, baselines, numbers = [], [], []
    for _, group in table.groupby("patient_id", sort=False):
        score = None
        for number, ability in enumerate(group["ability"], 1):
            score = update_score(score, ability)
            scores.append(score)
            baselines.append(group["ability"].iloc[0])
            numbers.append(number)
    return table.assign(session_number=numbers, score=scores, baseline=baselines,
                        progress=[s - b for s, b in zip(scores, baselines)])


def load_model_terms():
    report = json.loads((config.MODELS_DIR / "assist" / "assist_model.json").read_text())
    return report["speed_slope"], report["knee"], report["rep_slope"]


def main():
    table = progress_table(*load_model_terms())
    for patient, group in table.groupby("patient_id"):
        last = group.iloc[-1]
        print(f"{patient:6} {len(group):2} sessions  baseline {last['baseline']:5.1f}  score {last['score']:5.1f}  "
              f"progress {last['progress']:+5.1f}  abilities {[round(a) for a in group['ability']]}")


if __name__ == "__main__":
    main()
