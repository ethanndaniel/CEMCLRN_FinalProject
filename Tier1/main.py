import cv2 #OpenCV library

#access webcam
webcam = cv2.VideoCapture(0)

#check if webcam opened
if not webcam.isOpened():
    print("Could not access webcam.")
    exit()

print("Press Q to quit.")

while True:
    #capture frame
    ret, frame = webcam.read()

    if not ret:
        print("Could not read frame.")
        break

    # display webcam feed with title
    cv2.imshow("Water Hydration Tracker", frame)

    # quit when 'Q' keyis pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# close webcam and window
webcam.release()
cv2.destroyAllWindows()
