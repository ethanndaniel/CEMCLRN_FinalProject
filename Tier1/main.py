import cv2
import mediapipe as mp #0.10.21 version since we'll use the solutions API
from collections import defaultdict
from ultralytics import YOLO


#detection settings
MODEL_PATH = "yolo26s.pt" #yolo model path
CONF = 0.25               #confidence threshold
IMGSZ = 640               #image size
MIN_HITS = 3              #min detections to consider tracking

MAX_MISSES = 10           #max missed frames to keep tracking
MIN_AREA_FRAC = 0.01      #min frame fraction for valid detection

#target classes confidence thresholds
TARGET_CLASSES = {"tumbler": 0.25, "cup": 0.30, "bottle": 0.35}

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
if not webcam.isOpened():
    print("Could not access webcam.")
    raise SystemExit(1)

#tracking data: detection hits and last seen info
hits = defaultdict(int)
last_seen = {}
frame_no = 0

print("Tumbler detection started. Press Q to quit.")

#refs for setting up YOLO and prebuilt water bottle model:
#https://www.geeksforgeeks.org/computer-vision/object-detection-with-yolo-and-opencv/
#https://universe.roboflow.com/pornsawan/water-bottle-pbnbm/fork
while True:
    #load frame
    ret, frame = webcam.read()
    if not ret:
        print("Could not read frame.")
        break

    frame_no += 1
    h, w = frame.shape[:2]

    #convert frame from bgr to rgb (mediapipe uses rgb, opencv uses bgr)
    rgb_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    #detect and draw body landmarks
    pose_results = pose.process(rgb_frame)

    if pose_results.pose_landmarks:
        mp_draw.draw_landmarks(frame, pose_results.pose_landmarks,mp_pose.POSE_CONNECTIONS)


    #get landmark coordinates
    #nose = approximate mouth position, left/right wrists = approximate hand position
    if pose_results.pose_landmarks:

        landmarks = pose_results.pose_landmarks.landmark

        #get nose position
        nose = landmarks[mp_pose.PoseLandmark.NOSE]

        #get wrist positions
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

        #initialize wrist
        selected_wrist = None
        wrist_name = "No wrist detected"

        #check left wrist visibility
        if left_wrist.visibility > 0.5:
            selected_wrist = left_wrist
            wrist_name = "Left wrist"

        #check right wrist visibility
        if right_wrist.visibility > 0.5:

            #select right if left isnt visible
            if selected_wrist is None:
                selected_wrist = right_wrist
                wrist_name = "Right wrist"

        #get wrist coords
        if selected_wrist is not None:
            wrist_x = int(selected_wrist.x * w)
            wrist_y = int(selected_wrist.y * h)

        # display either left/right wrist
        if selected_wrist is not None:

            cv2.circle(frame, (wrist_x, wrist_y), 8, (0, 255, 255), -1)
            cv2.putText(frame, wrist_name, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        else:
            cv2.putText(frame, "No visible wrist", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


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