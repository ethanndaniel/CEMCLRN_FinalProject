"""
Dashboard AP
  APP_TZ           timezone
  DAILY_SIP_GOAL   sips per day (default = 12)
"""
import os
import pickle
import random
import uuid
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Query

import database
import reminder
from analytics import drink_history

TZ = ZoneInfo(os.getenv("APP_TZ", "Asia/Manila"))
DAILY_SIP_GOAL = int(os.getenv("DAILY_SIP_GOAL", "12"))
DEMO_DEVICE = "demo-device"

router = APIRouter(prefix="/api")


# format timestamp to local timezone
def _local(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)

    return dt.astimezone(TZ)


# pick device to use
def _pick_device(device_id: Optional[str]) -> Optional[str]:
    """use current device."""

    if device_id:
        return device_id
    with database.connect() as c: row = c.execute("SELECT device_id FROM events ORDER BY received_at DESC LIMIT 1").fetchone()

    return row["device_id"] if row else None


# message for reminder
def _reminder_message(r: dict) -> str:
    if "reason" in r:
        return "No sip record yet - take a drink and system will start learning your drinking pattern."
    
    since = round(r["minutes_since_last_sip"])
    gap = round(r["expected_gap_min"])

    return f"It's been {since} min since your last sip. Drink about every {gap} min."


# dashboard summary
@router.get("/summary")
def summary(device_id: Optional[str] = None):
    """sips record, training progress, reminder."""

    device_id = _pick_device(device_id)

    events = database.get_events(device_id) if device_id else []
    today = datetime.now(TZ).date()

    today_sips = sum(1 for e in events
        if e["event_type"] == "drinking" and _local(e["timestamp"]).date() == today)
    
    r = reminder.check_reminder(device_id) if device_id else {"remind": False, "reason": "no history"}
    samples, _ = drink_history.build_dataset(events)

    # return summary
    return {
        "device_id": device_id,
        "goal_sips": DAILY_SIP_GOAL,
        "today_sips": today_sips,
        "percent": min(100, round(today_sips / DAILY_SIP_GOAL * 100)),
        "training": {"samples": len(samples), "needed": drink_history.MIN_SIPS},
        "reminder": {"remind": bool(r["remind"]), "message": _reminder_message(r)},
    }


# recent events
@router.get("/events")
def recent_events(device_id: Optional[str] = None, limit: int = Query(10, ge=1, le=100)):

    device_id = _pick_device(device_id)
    events = database.get_events(device_id) if device_id else []

    return list(reversed(events))[:limit]


# retrain model
@router.post("/retrain")
def retrain(device_id: Optional[str] = None):
    """train on this device."""

    device_id = _pick_device(device_id)
    result = drink_history.train(device_id)

    if not result["trained"]:
        return {"trained": False, "reason": result["reason"]}

    events = database.get_events(device_id)
    _, gaps = drink_history.build_dataset(events)
    model = pickle.loads(database.load_active_model()["blob"])
    expected_gap = drink_history.predict_next_gap(model, events)

    last_sip = _local([e for e in events if e["event_type"] == "drinking"][-1]["timestamp"])
    since = (datetime.now(TZ) - last_sip).total_seconds() / 60

    # model statistics
    return {
        "trained": True,
        "average_gap_min": round(sum(gaps) / len(gaps), 1),
        "minutes_until_next_sip": round(expected_gap - since, 1),
    }


###CODE BEYOND THIS POINT IS FOR TESTING###

# demo event for dashboard (no camera needed)
def _demo_event(event_type: str, t: datetime, **fields) -> dict:
    return {
        "event_id": fields.pop("event_id", uuid.uuid4().hex),
        "event_type": event_type,
        "device_id": DEMO_DEVICE,
        "timestamp": t.isoformat(timespec="milliseconds"),
        **fields,
    }


# demo a sip event
@router.post("/demo/sip")
def demo_sip():
    """TESTING: camera saw one sip"""

    now = datetime.now(TZ)
    dur = round(random.uniform(2, 6), 2)

    ev = _demo_event(
        "drinking", now - timedelta(seconds=dur),
        end_time=now.isoformat(timespec="milliseconds"),
        duration_s=dur, container="bottle", track_id=1,
        confidence=round(random.uniform(0.7, 0.95), 3),
    )

    return {"new": database.insert_events([ev])}


# demo one week's worth of sips for retrain model
@router.post("/demo/seed")
def demo_seed():
    """TESTING: week's worth of sips for retraining model"""
    
    rng = random.Random(7)
    now = datetime.now(TZ)
    cutoff = now - timedelta(minutes=90)
    events = []

    for back in range(6, -1, -1):
        day = (now - timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)

        t = day + timedelta(hours=8, minutes=rng.randint(0, 20))

        events.append(_demo_event("container_appeared", t - timedelta(minutes=2),
                      event_id=f"demo-appear-{day.date()}", container="bottle", track_id=1, confidence=0.9))
        
        end_of_day = day + timedelta(hours=22)

        while t < end_of_day and t < cutoff:
            dur = round(rng.uniform(2, 6), 2)

            events.append(_demo_event(
                "drinking", t, event_id=f"demo-sip-{t.isoformat()}",
                end_time=(t + timedelta(seconds=dur)).isoformat(timespec="milliseconds"),
                duration_s=dur, container="bottle", track_id=1,
                confidence=round(rng.uniform(0.7, 0.95), 3),
            ))

            # sip frequency
            base = 35 if t.hour < 12 else 55 if t.hour < 17 else 45
            t += timedelta(minutes=max(15, rng.gauss(base, 8)))

        if back > 0:
            events.append(_demo_event("container_removed", end_of_day,
                          event_id=f"demo-remove-{day.date()}", container="bottle", track_id=1, confidence=0.9))
            
    return {"device_id": DEMO_DEVICE, "new": database.insert_events(events)}


# delete demo events
@router.post("/demo/reset")
def demo_reset():
    """TESTING: delete demo events"""
    with database.connect() as c:
        n = c.execute("DELETE FROM events WHERE device_id = ?", (DEMO_DEVICE,)).rowcount
    return {"deleted": n}