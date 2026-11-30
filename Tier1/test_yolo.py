#Testing File for library/model detections

from ultralytics import YOLO

# load model
model = YOLO("model/bottle_detection.pt")

# display info
print("Bottle Detection Model loaded")
print("Detected classes:", model.names)
