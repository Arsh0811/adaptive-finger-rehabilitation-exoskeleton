"""Download stroke-trainer sessions for chosen patients from Firebase.

Usage: python tools/download_sessions.py [PATIENT_ID ...]   (default: X001-X010 and X0011-X0020)
       python tools/download_sessions.py --all --out data/controller   every session (controller training)
Writes <out>/raw/<session_id>.json (summary, trials, samples as downloaded) and
<out>/{sessions,trials,samples}.csv with one row per session / trial / 100 ms sample (default out:
data/firebase). Reads both layouts: the old /training_sessions, /training_trials, /training_samples
and the current /patients/<patient_id>/<date>/<session_id>/{summary,trials,samples}.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pai.cloud import Firebase  # noqa: E402

ROOT = "strokeTrainer"
OUT = Path(__file__).resolve().parent.parent / "data" / "firebase"
DEFAULT_PATIENTS = [f"X{n:03d}" for n in range(1, 11)] + [f"X{n:04d}" for n in range(11, 21)]


def as_list(value):
    """Firebase returns arrays with integer keys either as lists or as dicts."""
    if isinstance(value, dict):
        return [value[k] for k in sorted(value, key=int)]
    return value or []


def flatten(record, prefix=""):
    row = {}
    for key, value in record.items():
        if isinstance(value, dict):
            row.update(flatten(value, f"{prefix}{key}_"))
        elif isinstance(value, list):
            row[prefix + key] = json.dumps(value)
        else:
            row[prefix + key] = value
    return row


def sample_rows(session_id, chunks):
    rows = []
    for chunk in as_list(chunks):
        if not chunk:
            continue
        columns = {k: as_list(v) for k, v in chunk.items() if isinstance(v, (list, dict))}
        length = max((len(v) for v in columns.values()), default=0)
        scalars = {k: v for k, v in chunk.items() if k not in columns}
        for i in range(length):
            row = {"session_id": session_id, **scalars}
            row.update({k: v[i] if i < len(v) else None for k, v in columns.items()})
            rows.append(row)
    return rows


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_sessions(firebase, wanted):
    """{session_id: (summary, trials_path, samples_path)} for complete sessions of the wanted patients."""
    found = {}
    old = firebase.get(f"{ROOT}/training_sessions") or {}
    for sid, summary in old.items():
        if summary and (wanted is None or summary.get("patient_id") in wanted):
            found[sid] = (summary, f"{ROOT}/training_trials/{sid}", f"{ROOT}/training_samples/{sid}")
    for patient in firebase.get(f"{ROOT}/patients", shallow="true") or {}:
        if wanted is not None and patient not in wanted:
            continue
        for date in firebase.get(f"{ROOT}/patients/{patient}", shallow="true") or {}:
            for sid in firebase.get(f"{ROOT}/patients/{patient}/{date}", shallow="true") or {}:
                base = f"{ROOT}/patients/{patient}/{date}/{sid}"
                summary = firebase.get(f"{base}/summary")
                if summary and summary.get("complete"):
                    found[sid] = (summary, f"{base}/trials", f"{base}/samples")
    return dict(sorted(found.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patients", nargs="*")
    parser.add_argument("--all", action="store_true", help="every patient / finger ID")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    patients = None if args.all else set(args.patients or DEFAULT_PATIENTS)
    out = args.out if args.out.is_absolute() else Path(__file__).resolve().parent.parent / args.out
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    firebase = Firebase()
    chosen = find_sessions(firebase, patients)

    session_rows, trial_rows, all_samples = [], [], []
    for n, (sid, (summary, trials_path, samples_path)) in enumerate(chosen.items(), 1):
        print(f"[{n}/{len(chosen)}] {summary['patient_id']} {sid}", flush=True)
        trials = [t for t in as_list(firebase.get(trials_path)) if t]
        chunks = firebase.get(samples_path)
        (raw_dir / f"{sid}.json").write_text(json.dumps({"summary": summary, "trials": trials, "samples": chunks}))
        session_rows.append(flatten(summary))
        trial_rows += [{"session_id": sid, **flatten(t)} for t in trials]
        all_samples += sample_rows(sid, chunks)

    write_csv(out / "sessions.csv", session_rows)
    write_csv(out / "trials.csv", trial_rows)
    write_csv(out / "samples.csv", all_samples)
    missing = sorted((patients or set()) - {s["patient_id"] for s, _, _ in chosen.values()})
    print(f"{len(chosen)} sessions, {len(trial_rows)} trials, {len(all_samples)} samples -> {out}")
    if missing:
        print("no sessions for:", ", ".join(missing))


if __name__ == "__main__":
    main()
