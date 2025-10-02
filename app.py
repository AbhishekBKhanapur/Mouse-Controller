import streamlit as st
import base64
import cv2
import numpy as np
import mediapipe as mp
import pyautogui

# Page config – MUST be the first Streamlit command
st.set_page_config(page_title="AI Virtual Mouse", layout="centered")

# --- Set background ---
def set_bg(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Set background image
set_bg("bg.jpeg")


# UI Title (Professional & Clean)
st.markdown("<h1 style='text-align: center; color: white;'>AI Virtual Mouse</h1>", unsafe_allow_html=True)

# UI Description (Official & Concise)
st.markdown("""
<div style='color: white; text-align: center; font-size: 18px;'>
Welcome to the AI Virtual Mouse.<br>
Control your system cursor seamlessly with hand gestures.<br>
Use the <b>Index + Thumb</b> pinch for left-click and <b>Index + Middle</b> pinch for right-click.<br>
Start the webcam to begin.
</div>
""", unsafe_allow_html=True)



# Start Button
start = st.button("🚀 Start Virtual Mouse")

if start:
    st.info("Starting... (Press 'q' in the webcam window to stop)")

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)

    # Initialize MediaPipe Hands
    mpHands = mp.solutions.hands
    hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    mpDraw = mp.solutions.drawing_utils

    # Screen size
    screen_width, screen_height = pyautogui.size()

    # Smoothening variables
    prev_x, prev_y = 0, 0
    smoothening = 7

    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)
        h, w, c = img.shape
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                lmList = []
                for id, lm in enumerate(handLms.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append((cx, cy))
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)

                # Cursor Movement - Index Finger
                index_x, index_y = lmList[8]
                thumb_x, thumb_y = lmList[4]
                middle_x, middle_y = lmList[12]

                screen_x = np.interp(index_x, [0, w], [0, screen_width])
                screen_y = np.interp(index_y, [0, h], [0, screen_height])
                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening
                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

                # Left Click: Index + Thumb
                distance_left = np.hypot(index_x - thumb_x, index_y - thumb_y)
                if distance_left < 40:
                    pyautogui.click(button='left')
                    cv2.circle(img, (index_x, index_y), 15, (0, 255, 0), cv2.FILLED)

                # Right Click: Index + Middle
                distance_right = np.hypot(index_x - middle_x, index_y - middle_y)
                if distance_right < 40:
                    pyautogui.click(button='right')
                    cv2.circle(img, (index_x, index_y), 15, (0, 0, 255), cv2.FILLED)

                mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

        cv2.imshow("AI Virtual Mouse", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
