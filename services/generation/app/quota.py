# ------------------------------------------------------------------------------------------------------
# Script Name: quota.py
# Description: QuotaTracker persists a per-day request counter to a JSON file.
# ------------------------------------------------------------------------------------------------------

import json
import os
import threading
from datetime import date, datetime, timedelta, timezone


class QuotaTracker:
    """Tracks how many generations have been used today against a daily limit."""

    def __init__(self, daily_limit: int, path: str):
        self.daily_limit = daily_limit
        self.path = path
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "QuotaTracker":
        return cls(
            daily_limit=int(os.environ.get("DAILY_QUOTA", "").strip() or "10000"),
            path=os.environ.get("QUOTA_FILE", "").strip() or "/data/quota/quota.json",
        )

    def _load(self) -> dict:
        today = date.today().isoformat()

        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    data = json.load(f)
                if data.get("date") == today:
                    return data
            except (OSError, json.JSONDecodeError):
                pass  # a corrupt counter file resets rather than taking the service down

        return {"date": today, "count": 0}

    @property
    def used(self) -> int:
        return self._load()["count"]

    @property
    def remaining(self) -> int:
        return max(0, self.daily_limit - self.used)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def increment(self) -> None:
        with self._lock:
            data = self._load()
            data["count"] += 1

            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(data, f)

    @staticmethod
    def resets_at() -> str:
        tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
        return datetime.combine(tomorrow, datetime.min.time(), tzinfo=timezone.utc).isoformat()

    def snapshot(self) -> dict:
        return {"remaining": self.remaining, "limit": self.daily_limit}
