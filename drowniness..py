import cv2
import numpy as np
import dlib
from imutils import face_utils
import pygame  # Sound alert added
import threading  # To play sound without freezing video

# Start video capture
cap = cv2.VideoCapture(0)

# Load dlib's face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Counters and state tracking
sleep = 0
drowsy = 0
active = 0
status = ""
color = (0, 0, 0)

# Function to play alert sound
def play_alert():
    pygame.mixer.init()

pygame.mixer.music.load("danger.wav")
    pygame.mixer.music.play()

# Distance function
def compute(ptA, ptB):
    return np.linalg.norm(ptA - ptB)

# Blink ratio calculation
def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)
    if ratio > 0.25:
        return 2
    elif 0.21 < ratio <= 0.25:
        return 1
    else:
        return 0

# Main loop
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = detector(gray)

    for face in faces:
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        # Draw rectangle around face
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Detect landmarks
        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # Blink detection for both eyes
        right_blink = blinked(landmarks[36], landmarks[37], landmarks[38],
                              landmarks[41], landmarks[40], landmarks[39])
        left_blink = blinked(landmarks[42], landmarks[43], landmarks[44],
                             landmarks[47], landmarks[46], landmarks[45])

        # Status logic
        if left_blink == 0 or right_blink == 0:
            sleep += 1
            drowsy = 0
            active = 0
            if sleep > 6:
                status = "SLEEPING !!!"
                color = (255, 0, 0)
                play_alert()  # Play sound alert
        elif left_blink == 1 or right_blink == 1:
            sleep = 0
            active = 0
            drowsy += 1
            if drowsy > 6:
                status = "Drowsy ! Wake up"
                color = (0, 0, 255)
        else:
            drowsy = 0
            sleep = 0
            active += 1
            if active > 6:
                status = "Active :)"
                color = (0, 255, 0)

        # Display status
        cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, color, 3)

        # Draw landmarks
        for n in range(68):
            (x, y) = landmarks[n]
            cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)

    # Show frame
    cv2.imshow("Drowsiness Detector", frame)

    # Exit on ESC key
    key = cv2.waitKey(1)
    if key == 27:
        break

# Release and close
cap.release()
cv2.destroyAllWindows()