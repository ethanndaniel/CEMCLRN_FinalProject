import cv2
from collections import defaultdict
from ultralytics import YOLO

#detection settings
MODEL_PATH = "yolo26s.pt" #yolo model path
CONF = 0.25               #confidence threshold
IMGSZ = 640               #image size
MIN_HITS = 3              #min detections to consider tracking

MAX_MISSES = 10           #max missed frames to keep tracking
MIN_AREA_FRAC = 0.01      #min frame fraction for valid detection

# target classes confidence thresholds
TARGET_CLASSES = {"tumbler": 0.25, "cup": 0.30, "bottle": 0.35}

#load model and get class IDs
model = YOLO(MODEL_PATH)
class_ids = [i for i, n in model.names.items() if n in TARGET_CLASSES]


#open webcam
webcam = cv2.VideoCapture(0)
if not webcam.isOpened():
    print("Could not access webcam.")
    raise SystemExit(1)

#tracking data: detection hits and last seen info
hits = defaultdict(int)
last_seen = {}
frame_no = 0

print("Tumbler detection started. Press Q to quit.")

#refs: https://www.geeksforgeeks.org/computer-vision/object-detection-with-yolo-and-opencv/
#refs: https://universe.roboflow.com/pornsawan/water-bottle-pbnbm/fork
while True:
    #load frame
    ret, frame = webcam.read()
    if not ret:
        print("Could not read frame.")
        break
    frame_no += 1
    h, w = frame.shape[:2]

    #track detected objects with the YOLO model
    results = model.track(frame, conf=CONF, imgsz=IMGSZ, classes=class_ids, persist=True, verbose=False)

    for box in results[0].boxes:
        if box.id is None:
            continue

        #get detection info
        tumbler_id = int(box.id[0])
        name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])

        if conf < TARGET_CLASSES[name]:
            continue

        #check if detected object is large enough to be valid
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if (x2 - x1) * (y2 - y1) < MIN_AREA_FRAC * w * h:
            continue

        #update tracking info
        hits[tumbler_id] += 1
        last_seen[tumbler_id] = (frame_no, (x1, y1, x2, y2), f"tumbler ({name}) {conf:.2f}")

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

    #exit with "Q" key
    cv2.imshow("Water Hydration Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#close webcam and windows
webcam.release()
cv2.destroyAllWindows()