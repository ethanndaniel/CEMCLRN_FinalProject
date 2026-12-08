from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
import database, reminder
from analytics import drink_history

app = FastAPI()


class Drink_Event(BaseModel):
    event_id: str
    event_type: str
    device_id: str
    timestamp: str
    end_time: Optional[str] = None
    duration_s: Optional[float] = None
    container: Optional[str] = None
    track_id: Optional[int] = None
    confidence: Optional[float] = None

@app.post("/events")
def ingest(events: List[Drink_Event]):
    new = database.insert_events([e.model_dump() for e in events])
    return {"received": len(events), "new": new}
    
@app.get("/events")
def list_events(device_id: Optional[str] = None):
    return database.get_events(device_id)

@app.post("/train")
def train(device_id: Optional[str] = None):
    return drink_history.train(device_id)

@app.get("/model")
def model_info():
    row = database.load_active_model()
    return {k: v for k, v in row.items() if k != "blob"} if row else {"model": None}

@app.get("/reminder/{device_id}")
def get_reminder(device_id: str):
    return reminder.check_reminder(device_id)


# use FastAPI app for dashboard
from fastapi.staticfiles import StaticFiles
from dashboard_api import router as dashboard_router

app.include_router(dashboard_router)
app.mount("/", StaticFiles(directory="static", html=True), name="static")