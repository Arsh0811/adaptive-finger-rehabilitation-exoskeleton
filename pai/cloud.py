"""Download finished trials from Firebase into data/raw/<trial_id>.json.

Usage: python -m pai.cloud
Files already downloaded are never re-fetched or modified, so data/raw is the preserved original.
"""

import json

import requests

from . import config


class Firebase:
    def __init__(self):
        credentials = config.firebase_credentials()
        self.url = credentials["FIREBASE_DATABASE_URL"]
        response = requests.post(
            "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword",
            params={"key": credentials["FIREBASE_API_KEY"]},
            json={"email": credentials["FIREBASE_USER_EMAIL"], "password": credentials["FIREBASE_USER_PASSWORD"],
                  "returnSecureToken": True},
            timeout=15,
        )
        response.raise_for_status()
        self.token = response.json()["idToken"]

    def get(self, path, **params):
        response = requests.get(f"{self.url}/{path}.json", params={"auth": self.token, **params}, timeout=30)
        if response.status_code in (401, 403):
            # the URL carries the sign-in token, so it is left out of the message
            raise PermissionError(f"Firebase denied reading /{path} ({response.status_code}) - "
                                  f"the database rules must allow this signed-in user to read it")
        if not response.ok:
            raise RuntimeError(f"Firebase GET /{path} failed with HTTP {response.status_code}")
        return response.json()


def sync():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    firebase = Firebase()
    trials = firebase.get(f"{config.DB_ROOT}/trials") or {}
    downloaded = skipped = incomplete = 0
    for trial_id, record in sorted(trials.items()):
        path = config.RAW_DIR / f"{trial_id}.json"
        if not record or not record.get("complete"):
            incomplete += 1
            continue
        if path.exists():
            skipped += 1
            continue
        raw = {
            "trial": record,
            "intervals": firebase.get(f"{config.DB_ROOT}/intervals/{trial_id}"),
            "samples": firebase.get(f"{config.DB_ROOT}/samples/{trial_id}"),
        }
        path.write_text(json.dumps(raw))
        downloaded += 1
    print(f"downloaded {downloaded}, already had {skipped}, incomplete uploads ignored {incomplete}")
    print(f"raw trials in {config.RAW_DIR}")


if __name__ == "__main__":
    sync()
