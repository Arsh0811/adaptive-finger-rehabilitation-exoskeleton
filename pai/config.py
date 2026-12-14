"""Shared settings for the laptop side. Values marked "firmware" must match pai-collector.ino."""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# PAI_DATA_DIR lets simulated runs live in a separate folder so they never mix with real data.
DATA_DIR = Path(os.environ.get("PAI_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"                    # one JSON per trial, exactly as downloaded; never edited
TABLES_DIR = DATA_DIR / "tables"              # trials.csv, intervals.csv, samples.csv
CONTROLLER_LOG_DIR = DATA_DIR / "controller_logs"  # candidate predictions made by the laptop controller
SPLITS_FILE = DATA_DIR / "splits.json"
MODELS_DIR = Path(os.environ.get("PAI_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("PAI_RESULTS_DIR", ROOT / "results"))
DB_ROOT = "pai"

# Firmware constants.
SAMPLE_PERIOD_MS = 20
PWM_MAX = 230
LAGS_MS = (0, 100, 200, 400)

# Interval flags (firmware).
IV_ENDPOINT_HOLD = 1
IV_CLAMPED = 2
IV_DEAD_TIME = 4
IV_SAFETY_STOP = 8
IV_STOPPED_EARLY = 16
IV_PARTIAL = 32
S_FAULT_MASK = 1 | 2  # sample flags: sensor fault, encoder fault

# Commands the laptop controller may choose from. Keep them inside the verified operating limits.
CANDIDATE_PWMS = [-220, -190, -160, -130, 0, 130, 160, 190, 220]

# Written validity rule for training intervals (see dataset.py).
DURATION_TOLERANCE = 0.25        # keep intervals lasting H * (1 ± 0.25)
MAX_DECISION_LATENCY_MS = 100    # remote decisions slower than this are excluded
INVALID_FLAGS = IV_STOPPED_EARLY | IV_SAFETY_STOP | IV_PARTIAL

# Roles: data (exploration for training), reset (return to start), dev (tuning), eval (final test).
TRAINING_ROLES = ("data", "reset")


def firebase_credentials():
    """Reads the same gitignored credentials.h the ESP32 uses; environment variables override it."""
    values = {}
    header = ROOT / "credentials.h"
    if header.exists():
        values = dict(re.findall(r'const\s+char\s*\*\s*(FIREBASE_\w+)\s*=\s*"([^"]*)"', header.read_text()))
    for key in ("FIREBASE_API_KEY", "FIREBASE_DATABASE_URL", "FIREBASE_USER_EMAIL", "FIREBASE_USER_PASSWORD"):
        values[key] = os.environ.get(key, values.get(key, ""))
        if not values[key] or values[key].startswith("YOUR_"):
            raise SystemExit(f"{key} missing: fill in credentials.h or set the environment variable")
    values["FIREBASE_DATABASE_URL"] = values["FIREBASE_DATABASE_URL"].rstrip("/")
    return values
