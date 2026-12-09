import os, sqlite3, time
from pathlib import Path

#DB_PATH env var lets the cloud host point the database to a persistent disk
DB_PATH = Path(os.getenv("DB_PATH", Path(__file__).resolve().parent / "data" / "tier2.db"))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            device_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            end_time TEXT,
            duration_s REAL,
            container TEXT,
            track_id INTEGER,
            confidence REAL,
            received_at REAL
        );

        CREATE INDEX IF NOT EXISTS idx_events_dev_time ON events(device_id, timestamp);

        CREATE TABLE IF NOT EXISTS models(
            version INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at REAL,
            n_events INTEGER,
            metrics TEXT,
            is_active INTEGER DEFAULT 0,
            blob BLOB
        );
        """)
# Function to add events in the database
def insert_events(events):
    rows = [(e["event_id"], e["event_type"], e["device_id"], e["timestamp"],
             e.get("end_time"), e.get("duration_s"), e.get("container"),
             e.get("track_id"), e.get("confidence"), time.time()) for e in events]
    with connect() as c:
        before = c.total_changes
        c.executemany("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return c.total_changes - before # This dictates how many are new
# Function to select events to view in the database if it exists 
def get_events(device_id=None, event_type=None):
    q, args = "SELECT * FROM events WHERE 1=1", []
    if device_id: q += " AND device_id=?"; args.append(device_id)
    if event_type: q += " AND event_type=?"; args.append(event_type)
    with connect() as c:
        return [dict(r) for r in c.execute(q + " ORDER BY timestamp", args)]
# Function to save the model
def save_model(blob, metrics_json, n_events):
    with connect() as c:
        c.execute("UPDATE models SET is_active=0")
        cur = c.execute("INSERT INTO models (created_at, n_events, metrics, is_active, blob) "
                        "VALUES (?,?,?,1,?)", (time.time(), n_events, metrics_json, blob)) 
        return cur.lastrowid
# Function to load the active model
def load_active_model():
    with connect() as c:
        row = c.execute("SELECT * FROM models WHERE is_active=1 ORDER BY version DESC LIMIT 1").fetchone()
        return dict(row) if row else None

init_db()