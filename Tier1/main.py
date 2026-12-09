import cv2
import mediapipe as mp #0.10.21 version since we'll use the solutions API
from collections import defaultdict
from ultralytics import YOLO

import os
import time
from pathlib import Path

from cloud_sync import CloudSyncer
from events import ContainerPresenceTracker, DrinkingEventTracker, EventLogger


#detection settings
MODEL_PATH = "yolo26s.pt" #yolo model path
CONF = 0.20               #confidence threshold
IMGSZ = 640               #image size
MIN_HITS = 3              #min detections to consider tracking

MAX_MISSES = 15           #max missed frames to keep tracking
MIN_AREA_FRAC = 0.0025      #min frame fraction for valid detection

#target classes confidence thresholds
TARGET_CLASSES = {"tumbler": 0.15, "cup": 0.20, "bottle": 0.15}

#wrist detection settings to consider as drinking action
WRIST_VISIBILITY_THRESHOLD = 0.5
WRIST_BOTTLE_THRESHOLD = 0.12
HOLDING_FRAMES_THRESHOLD = 5
holding_counter = 0

BOTTLE_MOUTH_THRESHOLD = 0.10


#event settings (in seconds so they dont depend on fps)
MIN_DRINK_SECONDS = 1.0     #drinking must last this long to count as a sip
END_GRACE_SECONDS = 1.5     #drinking can drop for this long before the sip ends
APPEAR_AFTER_SECONDS = 1.0  #bottle must be seen this long to count as present
VANISH_AFTER_SECONDS = 5.0  #bottle must be gone this long to count as removed
EVENTS_PATH = Path(__file__).resolve().parent / "data" / "drinking_events.json"

#cloud sync settings (set HYDRATION_CLOUD_URL to the deployed tier 2 address, HYDRATION_API_KEY if tier 2 uses API_KEY)
CLOUD_URL = os.environ.get("HYDRATION_CLOUD_URL", "https://cemclrn-finalproject.onrender.com/")
CLOUD_API_KEY = os.environ.get("HYDRATION_API_KEY")
SYNC_INTERVAL_SECONDS = 10  #how often unsent events are retried


def main():
    global holding_counter

    #load model and get class IDs
    model = YOLO(MODEL_PATH)
    class_ids = [i for i, n in model.names.items() if n in TARGET_CLASSES]

    #ref for setting up mediapipe:
    #https://www.geeksforgeeks.org/machine-learning/face-and-hand-landmarks-detection-using-python-mediapipe-opencv/
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils


    #open webcam
    webcam = cv2.VideoCapture(0)
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not webcam.isOpened():
        print("Could not access webcam.")
        raise SystemExit(1)

    #tracking data: detection hits and last seen info
    hits = defaultdict(int)
    last_seen = {}
    frame_no = 0

    #events (sips + bottle presence) are saved to Tier1/data/drinking_events.json
    logger = EventLogger(EVENTS_PATH)
    drinking_tracker = DrinkingEventTracker(logger, MIN_DRINK_SECONDS, END_GRACE_SECONDS)
    presence_tracker = ContainerPresenceTracker(logger, APPEAR_AFTER_SECONDS, VANISH_AFTER_SECONDS)

    #uploads unsynced events to tier 2 in the background (keeps retrying while offline)
    syncer = CloudSyncer(logger, CLOUD_URL.rstrip("/") + "/events", CLOUD_API_KEY, SYNC_INTERVAL_SECONDS)
    syncer.start()

    fps = 0.0
    prev_time = None
    last_event_text = ""
    last_event_until = 0.0

    #show + print an event when it gets saved
    def announce(event):
        nonlocal last_event_text, last_event_until
        detail = f" {event['duration_s']}s" if "duration_s" in event else ""
        last_event_text = f"LOGGED: {event['event_type']}{detail}"
        last_event_until = time.time() + 3
        print(f"[event] {event['timestamp']} {event['event_type']}{detail} ({event.get('container')})")
        syncer.wake.set()  #upload the new event right away

    print("Tumbler detection started. Press Q to quit.")

    #the finally at the bottom saves an unfinished sip and closes the webcam when quitting
    try:
        #refs for setting up YOLO and prebuilt water bottle model:
        #https://www.geeksforgeeks.org/computer-vision/object-detection-with-yolo-and-opencv/
        #https://universe.roboflow.com/pornsawan/water-bottle-pbnbm/fork
        while True:
            #load frame
            ret, frame = webcam.read()
            if not ret:
                print("Could not read frame.")
                break

            now = time.time()
            frame_no += 1
            h, w = frame.shape[:2]

            #smoothed fps, to check if the laptop can keep up
            if prev_time is not None and now > prev_time:
                fps = 0.9 * fps + 0.1 * (1.0 / (now - prev_time)) if fps else 1.0 / (now - prev_time)
            prev_time = now

            #convert frame from bgr to rgb (mediapipe uses rgb, opencv uses bgr)
            rgb_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

            #detect and draw body landmarks
            pose_results = pose.process(rgb_frame)

            if pose_results.pose_landmarks:
                mp_draw.draw_landmarks(frame, pose_results.pose_landmarks,mp_pose.POSE_CONNECTIONS)


            #initialize nose and wrist coordinates
            nose_x = None
            nose_y = None

            selected_wrist = None
            wrist_x = None
            wrist_y = None

            #every visible wrist (left and right), used for the drinking check
            wrist_points = []

            #get landmark coordinates
            #nose = approximate mouth position, left/right wrists = approximate hand position
            if pose_results.pose_landmarks:

                landmarks = pose_results.pose_landmarks.landmark

                #get nose position
                nose = landmarks[mp_pose.PoseLandmark.NOSE]
                nose_x = int(nose.x * w)
                nose_y = int(nose.y * h)

                #get wrist positions
                left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
                right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

                #initialize wrist
                selected_wrist = None
                wrist_name = "No wrist detected"

                #check left wrist visibility
                if left_wrist.visibility > WRIST_VISIBILITY_THRESHOLD:
                    selected_wrist = left_wrist
                    wrist_name = "Left wrist"

                #check right wrist visibility
                if right_wrist.visibility > WRIST_VISIBILITY_THRESHOLD:

                    #select right if left isnt visible
                    if selected_wrist is None:
                        selected_wrist = right_wrist
                        wrist_name = "Right wrist"

                #get wrist coords
                if selected_wrist is not None:
                    wrist_x = int(selected_wrist.x * w)
                    wrist_y = int(selected_wrist.y * h)

                #keep both wrists for the drinking check, so drinking with the right hand works even if the left wrist is visible
                for wrist in (left_wrist, right_wrist):
                    if wrist.visibility > WRIST_VISIBILITY_THRESHOLD:
                        wrist_points.append((int(wrist.x * w), int(wrist.y * h)))

                # display either left/right wrist
                if selected_wrist is not None:

                    cv2.circle(frame, (wrist_x, wrist_y), 8, (0, 255, 255), -1)
                    cv2.putText(frame, wrist_name, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                else:
                    cv2.putText(frame, "No visible wrist", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


            #flags for drinking action
            holding_bottle = False
            wrist_near_bottle = False
            bottle_near_mouth = False

            #info of the container near the wrist / best confirmed container, saved in the events
            held_info = None
            best_info = None

            #track detected objects with the YOLO model
            results = model.track(frame, conf=CONF, imgsz=IMGSZ, classes=class_ids, persist=True, verbose=False)

            for box in results[0].boxes:

                #get detection info
                class_id = int(box.cls[0])
                name = model.names[class_id]
                conf = float(box.conf[0])

                if conf < TARGET_CLASSES[name]:
                    continue

                #get box coords
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                #use tracking ID 
                if box.id is not None:
                    tumbler_id = int(box.id[0])
                else:
                    tumbler_id = -1


                # check if bottle is near nose
                if nose_x is not None and nose_y is not None:

                    #find nearest point on the box
                    closest_x = max(x1, min(nose_x, x2))
                    closest_y = max(y1, min(nose_y, y2))

                    #get nose-to-bottle distance
                    mouth_distance = ((nose_x - closest_x) ** 2 + (nose_y - closest_y) ** 2) ** 0.5

                    # normalize distance
                    frame_diagonal = (w ** 2 + h ** 2) ** 0.5
                    normalized_mouth_distance = mouth_distance / frame_diagonal

                    # check if bottle is near mouth
                    if normalized_mouth_distance < BOTTLE_MOUTH_THRESHOLD:
                        bottle_near_mouth = True
                

                ###DRINKING ACTION DETECTION###

                #check every visible wrist (the holding counter is updated after this loop, once per frame)
                for wrist_x, wrist_y in wrist_points:

                    # find nearest point on box
                    closest_x = max(x1, min(wrist_x, x2))
                    closest_y = max(y1, min(wrist_y, y2))

                    #get wrist-to-bottle distance
                    wrist_distance = ((wrist_x - closest_x) ** 2 + (wrist_y - closest_y) ** 2 ) ** 0.5

                    #normalize distance
                    frame_diagonal = (w ** 2 + h ** 2) ** 0.5
                    normalized_wrist_distance = wrist_distance / frame_diagonal

                    #check if wrist is near bottle
                    if normalized_wrist_distance < WRIST_BOTTLE_THRESHOLD:
                        wrist_near_bottle = True
                        if held_info is None or conf > held_info["conf"]:
                            held_info = {"name": name, "track_id": tumbler_id, "conf": conf}


                #update tracking info
                hits[tumbler_id] += 1
                last_seen[tumbler_id] = (frame_no, (x1, y1, x2, y2), f"tumbler ({name}) {conf:.2f}")

                #best container seen for MIN_HITS frames, used for the presence events
                if hits[tumbler_id] >= MIN_HITS and (best_info is None or conf > best_info["conf"]):
                    best_info = {"name": name, "track_id": tumbler_id, "conf": conf}


            #update holding counter
            if wrist_near_bottle:
                holding_counter += 1
            else:
                holding_counter = max(0, holding_counter - 1)

            #cap the counter, otherwise holding stays on after the wrist leaves for as long as the bottle was held
            holding_counter = min(holding_counter, HOLDING_FRAMES_THRESHOLD * 2)

            #holding after frame threshold
            holding_bottle = holding_counter >= HOLDING_FRAMES_THRESHOLD


            #detect then display drinking position
            drinking_position = (holding_bottle and bottle_near_mouth)

            if drinking_position:
                cv2.putText(frame, "DRINKING ACTION", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            else:
                cv2.putText(frame, "NOT DRINKING", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


            # display if bottle is being held
            if holding_bottle:
                cv2.putText(frame, "BOTTLE: NEAR WRIST", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            else:
                cv2.putText(frame, "BOTTLE: NOT HELD", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


            #turn the drinking flag and bottle presence into events (saved to the json file)
            for event in drinking_tracker.update(now, drinking_position, held_info if drinking_position else None):
                announce(event)
            for event in presence_tracker.update(now, best_info):
                announce(event)

            #draw detections on the frame
            for tumbler_id, (seen, (x1, y1, x2, y2), label) in list(last_seen.items()):

            
                if frame_no - seen > MAX_MISSES:

                    del last_seen[tumbler_id]
                    hits.pop(tumbler_id, None)
                    continue

                if hits[tumbler_id] >= MIN_HITS:

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"#{tumbler_id} {label}", (x1, max(y1 - 10, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            #fps, sip state and last saved event
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Sip: {drinking_tracker.state} ({drinking_tracker.elapsed:.1f}s)  Events: {logger.count}",
                        (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if time.time() < last_event_until:
                cv2.putText(frame, last_event_text, (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            #exit with "Q" key
            cv2.imshow("Water Hydration Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        #save a sip that was still going when quitting
        event = drinking_tracker.flush()
        if event:
            announce(event)

        #last upload attempt before closing
        syncer.stop()

        #close webcam and windows
        webcam.release()
        pose.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()