import os
import time

import cv2
import keyboard
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------- Настройки ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

MARGIN = 0.15          # рамка по краям кадра (рабочая зона руки)
SMOOTHING = 5          # плавность курсора: больше = плавнее, но медленнее
ENABLE_CLICK = True   # включи True, когда проверишь, что Esc останавливает программу
CLICK_COOLDOWN = 0.5   # минимум секунд между кликами (защита от дребезга)

pyautogui.PAUSE = 0
screen_w, screen_h = pyautogui.size()


def fingers_up(hand):
    """Возвращает [указательный, средний, безымянный, мизинец]: True, если палец поднят."""
    tips = [8, 12, 16, 20]      # номера точек кончиков пальцев
    joints = [6, 10, 14, 18]    # номера точек средних суставов тех же пальцев
    # В кадре y растёт ВНИЗ, поэтому "кончик выше сустава" значит tip.y < joint.y
    return [hand[t].y < hand[j].y for t, j in zip(tips, joints)]


# ---------- Детектор рук ----------
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
prev_x, prev_y = pyautogui.position()
was_click_gesture = False      # был ли жест "два пальца" на прошлом кадре
last_click_time = 0.0
start_time = time.monotonic()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read from camera")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Рабочая зона
        x1, y1 = int(MARGIN * w), int(MARGIN * h)
        x2, y2 = int((1 - MARGIN) * w), int((1 - MARGIN) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            index_up, middle_up, ring_up, pinky_up = fingers_up(hand)
            index_tip = hand[8]

            # --- Определяем режим по комбинации поднятых пальцев ---
            if index_up and not middle_up and not ring_up and not pinky_up:
                mode = "MOVE"
            elif index_up and middle_up and not ring_up and not pinky_up:
                mode = "CLICK"
            else:
                mode = "STOP"

            # --- Действия ---
            if mode == "MOVE":
                nx = (index_tip.x - MARGIN) / (1 - 2 * MARGIN)
                ny = (index_tip.y - MARGIN) / (1 - 2 * MARGIN)
                nx = min(max(nx, 0), 1)
                ny = min(max(ny, 0), 1)
                target_x = nx * (screen_w - 1)
                target_y = ny * (screen_h - 1)

                cur_x = prev_x + (target_x - prev_x) / SMOOTHING
                cur_y = prev_y + (target_y - prev_y) / SMOOTHING
                pyautogui.moveTo(cur_x, cur_y)
                prev_x, prev_y = cur_x, cur_y

            elif mode == "CLICK":
                now = time.monotonic()
                # кликаем один раз в момент появления жеста и не чаще, чем раз в CLICK_COOLDOWN
                if ENABLE_CLICK and not was_click_gesture and now - last_click_time > CLICK_COOLDOWN:
                    pyautogui.click()
                    last_click_time = now

            was_click_gesture = (mode == "CLICK")

            # --- Подсказки на экране ---
            colors = {"MOVE": (0, 255, 0), "CLICK": (0, 0, 255), "STOP": (200, 200, 200)}
            cv2.circle(frame, (int(index_tip.x * w), int(index_tip.y * h)), 12, colors[mode], -1)
            cv2.putText(frame, f"Mode: {mode}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[mode], 2)
        else:
            was_click_gesture = False
            cv2.putText(frame, "No hand", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Air Mouse", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if keyboard.is_pressed('esc'):       # Esc работает из любого окна
            break

except pyautogui.FailSafeException:
    print("Stopped: cursor reached the screen corner (fail-safe).")

finally:
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()