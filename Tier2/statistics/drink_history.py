import json, pickle
from datetime import datetime
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score 
import database

MIN_SIPS = 30
MAX_GAP_MIN = 240 

def sip_times(events):
    sips = [e for e in events if e["event_type"] == "drinking"]
    return sorted(datetime.fromisoformat(e["timestamp"]) for e in sips)

def features(times, i):
    t = times[i]
    prev_gap = (t - times[i - 1]).total_seconds() / 60 if i > 0 else 0
    today_sips = sum(1 for x in times[: i + 1] if x.date() == t.date())
    return [t.hour + t.minute / 60, t.weekday(), prev_gap, today_sips]

def build_dataset(events):
    times = sip_times(events)
    X, y = [], []
    for i in range(len(times) - 1):
        gap = (times[i +  1] - times [i]).total_seconds() / 60
        if gap <= MAX_GAP_MIN:
            X.append(features(times, i)); y.append(gap)
    return X, y

def train(device_id=None):
    events = database.get_events(device_id)
    X, y = build_dataset(events)
    if len(X) < MIN_SIPS:
        return {"trained": False, "reason": f"need {MIN_SIPS} sips"}

    model = GradientBoostingRegressor(n_estimators=150, max_depth=3)
    mae = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error").mean()
    baseline = sum(abs(v - sum(y) / len(y)) for v in y) / len(y) # This predicts the average
    model.fit(X, y)

    metrics = {"mae_min": round(mae, 2), "baseline_mae_min": round(baseline, 2), "n_samples": len(X)}
    version = database.save_model(pickle.dumps(model), json.dumps(metrics), len(events))
    return {"trained": True, "version": version, **metrics}

def predict_next_gap(model, events):
    times = sip_times(events)
    return float(model.predict([features(times, len(times) - 1)])[0]) if times else None