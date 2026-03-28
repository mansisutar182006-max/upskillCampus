import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load model
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_output = ""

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
                probs = model.predict_proba([landmarks])[0]
                confidence = np.max(probs)
                prediction = model.classes_[np.argmax(probs)]

                if confidence > 0.6:
                    if prediction != last_output:
                        print("Detected:", prediction)
                        last_output = prediction

                    cv2.putText(frame, prediction, (10,50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Sign Language AI (0-9)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()