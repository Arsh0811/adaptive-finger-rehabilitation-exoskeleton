"""The one feature calculation used for training, live control and evaluation.

Input rows hold the state snapshot the ESP32 took before a command (bend and encoder counts at
0, 100, 200 and 400 ms ago, and the previous command) plus a "pwm" column: the command applied
(training) or a candidate command (live control). Only information available before the command
is used. Target and error are deliberately not features: they belong to the command selector.
"""

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "bend",
    "v_bend_0_100",
    "v_bend_100_200",
    "v_bend_200_400",
    "v_enc1_0_100",
    "v_enc1_100_200",
    "v_enc2_0_100",
    "v_enc2_100_200",
    "prev_pwm",
    "pwm",
    "reversal",
    "headroom",
]

STATE_COLUMNS = [f"{name}_{lag}" for name in ("bend", "enc1", "enc2") for lag in (0, 100, 200, 400)] + ["prev_pwm"]


def build_features(rows: pd.DataFrame) -> pd.DataFrame:
    bend = rows["bend_0"]
    pwm = rows["pwm"].astype(float)
    prev = rows["prev_pwm"].astype(float)
    features = pd.DataFrame(
        {
            "bend": bend,
            "v_bend_0_100": (rows["bend_0"] - rows["bend_100"]) / 0.1,
            "v_bend_100_200": (rows["bend_100"] - rows["bend_200"]) / 0.1,
            "v_bend_200_400": (rows["bend_200"] - rows["bend_400"]) / 0.2,
            "v_enc1_0_100": (rows["enc1_0"] - rows["enc1_100"]) / 0.1,
            "v_enc1_100_200": (rows["enc1_100"] - rows["enc1_200"]) / 0.1,
            "v_enc2_0_100": (rows["enc2_0"] - rows["enc2_100"]) / 0.1,
            "v_enc2_100_200": (rows["enc2_100"] - rows["enc2_200"]) / 0.1,
            "prev_pwm": prev,
            "pwm": pwm,
            "reversal": ((pwm * prev) < 0).astype(float),
            # room left to move in the commanded direction
            "headroom": np.where(pwm > 0, 100.0 - bend, np.where(pwm < 0, bend, 0.0)),
        },
        index=rows.index,
    )
    return features[FEATURE_NAMES].astype(float)


def candidate_rows(state: dict, candidates) -> pd.DataFrame:
    """One row per candidate command for a single live state (an @REQ payload)."""
    base = {column: float(state[column]) for column in STATE_COLUMNS}
    return pd.DataFrame([{**base, "pwm": float(pwm)} for pwm in candidates])
