#background uploader for tier 1: sends the events in drinking_events.json that are not synced yet to tier 2
#runs in its own thread so a slow or offline server never freezes the webcam loop
#safe to retry: tier 2 ignores events it already has (same event_id)

import threading

import requests


class CloudSyncer(threading.Thread):
    def __init__(self, logger, url, api_key=None, interval=10, batch=100):
        super().__init__(daemon=True)
        self.logger = logger
        self.url = url
        self.interval = interval          #seconds between upload attempts
        self.batch = batch                #max events per upload
        self.headers = {"X-API-Key": api_key} if api_key else {}
        self.wake = threading.Event()     #set() to upload right away
        self.stopping = threading.Event()
        self.online = None                #None = not tried yet

    def run(self):
        delay = self.interval
        while not self.stopping.is_set():
            self.wake.wait(delay)
            self.wake.clear()
            if self.stopping.is_set():
                break
            #wait longer after each failure (max 5 min) so a sleeping server isnt hammered
            delay = self.interval if self.sync_once() else min(delay * 2, 300)

    #uploads everything pending, returns False if the cloud could not be reached
    def sync_once(self):
        while True:
            pending = self.logger.pending(self.batch)
            if not pending:
                return True
            #the synced flag is local only, it is not part of the cloud event
            payload = [{k: v for k, v in e.items() if k != "synced"} for e in pending]
            try:
                requests.post(self.url, json=payload, headers=self.headers, timeout=10).raise_for_status()
            except requests.RequestException as err:
                if self.online is not False:
                    print(f"[sync] offline, will retry: {err}")
                self.online = False
                return False
            self.logger.mark_synced([e["event_id"] for e in pending])
            if self.online is not True:
                print("[sync] connected to cloud")
            self.online = True

    def stop(self):
        self.stopping.set()
        self.wake.set()
        self.join(timeout=2)
        self.sync_once()  #last try so the final sip is not left behind
