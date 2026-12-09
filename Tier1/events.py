#events for tier 1: sips + bottle presence, saved locally as json
#used by main.py, tested in test_yolo.py

import json
import os
import socket
import threading
import time
import uuid
import requests
from datetime import datetime
from pathlib import Path

DEVICE_ID = os.environ.get("HYDRATION_DEVICE_ID", socket.gethostname())


#local time with utc offset, ex: 2026-12-06T14:03:21.123+08:00
def iso(ts):
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="milliseconds")

# push events to cloud
def push_to_cloud(events, url="http://localhost:8000/events"):
    try:
        requests.post(url, json=events, timeout=5).raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"[events] upload failed, will retry {e}")
        return False

#saves event records to a json file (a list of events)
class EventLogger:
    def __init__(self, path, device_id=DEVICE_ID):
        self.path = Path(path)
        self.device_id = device_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()  #main loop and the cloud sync thread both use the events list
        self.events = self.load()

    def load(self):
        #missing or empty file = no events yet
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
        #unreadable file, keep it as a backup instead of overwriting it
        backup = self.path.with_name(f"{self.path.stem}.corrupt-{int(time.time())}{self.path.suffix}")
        self.path.replace(backup)
        print(f"[events] {self.path.name} was unreadable, saved as {backup.name}")
        return []

    def save(self):
        #write to a temp file first so a crash doesnt leave a half written json
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.events, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def log(self, event_type, timestamp, **fields):
        event = {
            "event_id": uuid.uuid4().hex,
            "event_type": event_type,
            "device_id": self.device_id,
            "timestamp": iso(timestamp),
            **fields,
        }
        with self.lock:
            self.events.append(event)
            self.save()
        return event

    #events not uploaded to the cloud yet (events without a synced key count as pending)
    def pending(self, limit=100):
        with self.lock:
            return [dict(e) for e in self.events if not e.get("synced")][:limit]

    #flag events as uploaded so they are not sent again
    def mark_synced(self, event_ids):
        ids = set(event_ids)
        with self.lock:
            for e in self.events:
                if e["event_id"] in ids:
                    e["synced"] = True
            self.save()

    @property
    def count(self):
        return len(self.events)


#turns the per frame drinking flag into one event per sip
#sip only counts if drinking lasted min_duration, and it ends after end_grace seconds without drinking
class DrinkingEventTracker:
    def __init__(self, logger, min_duration=1.0, end_grace=1.5):
        self.logger = logger
        self.min_duration = min_duration
        self.end_grace = end_grace
        self.reset()

    def reset(self):
        self.start = None
        self.last = None
        self.info = None
        self.conf_sum = 0.0
        self.n = 0

    @property
    def state(self):
        if self.start is None:
            return "idle"
        return "drinking" if self.last - self.start >= self.min_duration else "candidate"

    @property
    def elapsed(self):
        return 0.0 if self.start is None else self.last - self.start

    #call once per frame, returns the events that were saved (if any)
    def update(self, now, drinking, info=None):
        emitted = []
        if drinking:
            if self.start is None:
                self.start = now
            self.last = now
            if info:
                self.info = info
                self.conf_sum += info["conf"]
                self.n += 1
        elif self.start is not None and now - self.last >= self.end_grace:
            event = self.close()
            if event:
                emitted.append(event)
        return emitted

    #save a sip that is still going (call when quitting)
    def flush(self):
        return self.close() if self.start is not None else None

    def close(self):
        duration = self.last - self.start
        event = None
        if duration >= self.min_duration:
            info = self.info or {}
            event = self.logger.log(
                "drinking", self.start,
                end_time=iso(self.last),
                duration_s=round(duration, 2),
                container=info.get("name"),
                track_id=info.get("track_id"),
                confidence=round(self.conf_sum / self.n, 3) if self.n else None,
            )
        self.reset()
        return event


#container_appeared after its seen for appear_after seconds
#container_removed after its gone for vanish_after seconds (long, so a hand covering it doesnt count)
class ContainerPresenceTracker:
    def __init__(self, logger, appear_after=1.0, vanish_after=5.0):
        self.logger = logger
        self.appear_after = appear_after
        self.vanish_after = vanish_after
        self.present = False
        self.first_seen = None
        self.last_seen = None
        self.info = None

    def update(self, now, info):
        emitted = []
        if info is not None:
            self.last_seen = now
            self.info = info
            if self.first_seen is None:
                self.first_seen = now
            if not self.present and now - self.first_seen >= self.appear_after:
                self.present = True
                emitted.append(self.log("container_appeared", self.first_seen))
        elif self.last_seen is not None:
            gap = now - self.last_seen
            if not self.present and gap > self.appear_after:
                #it was only a flicker
                self.first_seen = None
            elif self.present and gap >= self.vanish_after:
                self.present = False
                emitted.append(self.log("container_removed", self.last_seen))
                self.first_seen = None
        return emitted

    def log(self, event_type, ts):
        info = self.info or {}
        return self.logger.log(event_type, ts, container=info.get("name"),
                               track_id=info.get("track_id"),
                               confidence=round(info["conf"], 3) if "conf" in info else None)