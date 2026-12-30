"""An anonymous identifier and start time for each browser session."""
from datetime import datetime, timezone
import secrets
from zoneinfo import ZoneInfo

APP = "MLPractice"
PREFIX = "ML"
EASTERN = ZoneInfo("America/New_York")
KEYS = ("session_id", "session_started")
# No 0/O or 1/I/L, so that an ID can be read aloud or retyped.
ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"


def start_session(state):
    """Runs on every rerun; only the first one sets the values."""
    if "session_id" not in state:
        block = lambda: "".join(secrets.choice(ALPHABET) for _ in range(4))
        state["session_id"] = f"{PREFIX}-{block()}-{block()}"
        state["session_started"] = datetime.now(timezone.utc)


def eastern(moment):
    return moment.astimezone(EASTERN).strftime("%Y-%m-%d %H:%M:%S US Eastern Time (%Z)")


def session_fields(session_id, started, dataset):
    return {
        "App": APP,
        "Session ID": session_id,
        "Session started": eastern(started),
        "Exported at": eastern(datetime.now(timezone.utc)),
        "Dataset": dataset,
    }
