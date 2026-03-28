import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

label = input("Enter gesture (0-9): ")
path = os.path.join(DATA_DIR, label)
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            x_list = []
            y_list = []

            for lm in hand.landmark:
                x_list.append(lm.x)
                y_list.append(lm.y)

            min_x = min(x_list)
            min_y = min(y_list)

            landmarks = []
            for lm in hand.landmark:
                landmarks.append(lm.x - min_x)
                landmarks.append(lm.y - min_y)

            if len(landmarks) == 42:
                np.save(f"{path}/{count}.npy", landmarks)
                count += 1

    cv2.putText(frame, f"{label}: {count}", (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Collect Data", frame)

    if cv2.waitKey(1) & 0xFF == 27 or count >= 200:
        break

cap.release()
cv2.destroyAllWindows()