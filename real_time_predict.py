import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter

# โหลดโมเดล + scaler
model = joblib.load("rf_model_Fi.pkl")
scaler = joblib.load("scaler_Fi.pkl")

# mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# กล้อง
cap = cv2.VideoCapture(0)

# smoothing buffer
prediction_buffer = deque(maxlen=10)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            feature = []

            # ข้อมือ
            wrist = hand_landmarks.landmark[0]

            wrist_x = wrist.x
            wrist_y = wrist.y

            # ใช้ระยะ wrist → middle finger tip เป็น scale
            middle_tip = hand_landmarks.landmark[12]

            scale = np.sqrt(
                (middle_tip.x - wrist_x)**2 +
                (middle_tip.y - wrist_y)**2
            )

            if scale == 0:
                scale = 1

            # normalize landmark
            for lm in hand_landmarks.landmark:

                norm_x = (lm.x - wrist_x) / scale
                norm_y = (lm.y - wrist_y) / scale

                feature.append(norm_x)
                feature.append(norm_y)

            if len(feature) == 42:

                feature_array = np.array(feature).reshape(1, -1)

                feature_scaled = scaler.transform(feature_array)

                prediction = model.predict(feature_scaled)[0]

                prediction_buffer.append(prediction)

                # smoothing
                most_common = Counter(prediction_buffer).most_common(1)[0][0]

                proba = model.predict_proba(feature_scaled)
                conf = np.max(proba)

                text = f"Chord: {most_common} ({conf*100:.1f}%)"

                cv2.putText(
                    frame,
                    text,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )

                # แสดง probability ทุก class
                y = 90
                for chord, p in zip(model.classes_, proba[0]):

                    t = f"{chord}: {p*100:.1f}%"

                    cv2.putText(
                        frame,
                        t,
                        (20,y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255,255,255),
                        1
                    )

                    y += 25

    cv2.imshow("AI Guitar Chord Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()