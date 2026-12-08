import pickle 
from datetime import datetime
import database
from statistics import drink_history

DEFAULT_GAP_MIN = 60 

def check_reminder(device_id):
    events = database.get_events(device_id, "drinking")
    if not events:
        return {"remind": False, "reason": "no history"}

    row = database.load_active_model()
    expected = DEFAULT_GAP_MIN
    if row:
        model = pickle.loads(row["blob"])
        expected = drink_history.predict_next_gap(model, events) or DEFAULT_GAP_MIN

    last = datetime.fromisoformat(events[-1]["timestamp"])
    since = (datetime.now().astimezone() - last).total_seconds() / 60
    return {"remind": since > expected * 1.25,
            "minutes_since_last_sip": round(since, 1),
            "expected_gap_min": round(expected, 1),
            "model_version": row["version"] if row else None}
