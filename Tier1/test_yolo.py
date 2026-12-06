#Testing File for library/model detections
#run from the repo root: python Tier1/test_yolo.py (no pytest needed)

import json
import sys
import tempfile
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from events import ContainerPresenceTracker, DrinkingEventTracker, EventLogger


#check the bottle model
def show_model_info():
    # load model
    model = YOLO(str(BASE_DIR / "model" / "bottle_detection.pt"))

    # display info
    print("Bottle Detection Model loaded")
    print("Detected classes:", model.names)


#tests for the event code (no camera needed)
INFO = {"name": "cup", "track_id": 1, "conf": 0.8}

#start time for the tests, needs to be a real date because windows cant convert tiny timestamps like 0.0 to local time
START = 1_800_000_000.0


def fresh(content=None):
    folder = Path(tempfile.mkdtemp())
    path = folder / "events.json"
    if content is not None:
        path.write_text(content)
    return EventLogger(path, device_id="test"), path


def test_sip_logged_once():
    logger, path = fresh()
    tracker = DrinkingEventTracker(logger, min_duration=1.0, end_grace=1.5)
    now, emitted = START, []

    #4 seconds of drinking at 10 fps
    for _ in range(40):
        emitted += tracker.update(now, True, INFO)
        now += 0.1
    assert tracker.state == "drinking" and not emitted

    #1 second flicker (shorter than the grace time)
    for _ in range(10):
        emitted += tracker.update(now, False)
        now += 0.1

    #drinking again, should still be the same sip
    for _ in range(10):
        emitted += tracker.update(now, True, INFO)
        now += 0.1
    assert not emitted

    #3 seconds idle, the sip closes
    for _ in range(30):
        emitted += tracker.update(now, False)
        now += 0.1
    assert len(emitted) == 1, emitted
    event = emitted[0]
    assert event["event_type"] == "drinking" and event["container"] == "cup"
    assert 5.8 < event["duration_s"] < 6.0, event
    saved = json.loads(path.read_text())
    assert len(saved) == 1 and saved[0]["device_id"] == "test"


def test_short_blip_ignored():
    logger, _ = fresh()
    tracker = DrinkingEventTracker(logger, 1.0, 1.5)
    now, out = START, []

    #only 0.3 seconds of drinking
    for _ in range(4):
        tracker.update(now, True, INFO)
        now += 0.1
    for _ in range(30):
        out += tracker.update(now, False)
        now += 0.1
    assert out == [] and logger.count == 0


def test_flush_on_quit():
    logger, _ = fresh()
    tracker = DrinkingEventTracker(logger, 1.0, 1.5)
    now = START
    for _ in range(30):
        tracker.update(now, True, INFO)
        now += 0.1
    assert tracker.flush() is not None and logger.count == 1
    assert tracker.flush() is None


def test_presence():
    logger, _ = fresh()
    tracker = ContainerPresenceTracker(logger, appear_after=1.0, vanish_after=5.0)
    now, out = START, []

    #seen for 0.5 s then gone, only a flicker
    for _ in range(5):
        out += tracker.update(now, INFO)
        now += 0.1
    for _ in range(15):
        out += tracker.update(now, None)
        now += 0.1
    assert out == []

    #seen for 1.5 s, counts as present
    for _ in range(15):
        out += tracker.update(now, INFO)
        now += 0.1
    assert [e["event_type"] for e in out] == ["container_appeared"]

    #hand covers it for 3 s, still present
    for _ in range(30):
        out += tracker.update(now, None)
        now += 0.1
    assert len(out) == 1

    #gone for more than 5 s, removed
    for _ in range(30):
        out += tracker.update(now, None)
        now += 0.1
    assert [e["event_type"] for e in out] == ["container_appeared", "container_removed"]


def test_empty_and_corrupt_file():
    #the repo has an empty (0 byte) events file
    logger, path = fresh(content="")
    logger.log("x", START)
    assert len(json.loads(path.read_text())) == 1

    #unreadable file is kept as a backup
    logger2, path2 = fresh(content="{not json")
    logger2.log("x", START)
    assert len(json.loads(path2.read_text())) == 1
    assert list(path2.parent.glob("*.corrupt-*"))

    #events are still there when the file is loaded again
    assert EventLogger(path).count == 1


if __name__ == "__main__":
    try:
        show_model_info()
    except Exception as e:
        #a model problem should not hide the other tests
        print(f"Could not load bottle_detection.pt: {e}")
    print()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"\nAll {len(tests)} tests passed.")