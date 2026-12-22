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

MARGIN = 0.15            # рабочая зона в кадре
SMOOTHING = 5            # плавность курсора
ENABLE_CLICK = True     # True включает клики, двойной клик и перетаскивание
STABLE_FRAMES = 4        # сколько кадров подряд жест должен держаться, чтобы сработать
ACTION_COOLDOWN = 0.4    # минимум секунд между кликами

pyautogui.PAUSE = 0
screen_w, screen_h = pyautogui.size()

COLORS = {               # цвета в формате BGR
    "MOVE": (0, 255, 0),
    "CLICK": (0, 0, 255),
    "DRAG": (0, 165, 255),
    "DOUBLE": (255, 0, 255),
    "STOP": (200, 200, 200),
}


def fingers_up(hand):
    """[указательный, средний, безымянный, мизинец]: True, если палец поднят."""
    tips = [8, 12, 16, 20]
    joints = [6, 10, 14, 18]
    return [hand[t].y < hand[j].y for t, j in zip(tips, joints)]


def classify(hand):
    """По поднятым пальцам определяет жест (режим)."""
    index_up, middle_up, ring_up, pinky_up = fingers_up(hand)
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "MOVE"
    if index_up and middle_up and not ring_up and not pinky_up:
        return "CLICK"
    if index_up and middle_up and ring_up and not pinky_up:
        return "DRAG"
    if index_up and middle_up and ring_up and pinky_up:
        return "DOUBLE"
    return "STOP"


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
active_mode = "STOP"        # режим, который программа считает текущим
candidate_mode = "STOP"     # режим-кандидат (ещё проверяем, стабилен ли он)
candidate_count = 0         # сколько кадров подряд держится кандидат
dragging = False            # зажата ли сейчас кнопка мыши
last_action_time = 0.0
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

        x1, y1 = int(MARGIN * w), int(MARGIN * h)
        x2, y2 = int((1 - MARGIN) * w), int((1 - MARGIN) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            index_tip = hand[8]
            raw_mode = classify(hand)          # что видно в ЭТОМ кадре

            # --- Фильтр стабильности: жест должен продержаться несколько кадров ---
            if raw_mode == candidate_mode:
                candidate_count += 1
            else:
                candidate_mode = raw_mode
                candidate_count = 1

            previous_mode = active_mode
            if candidate_count >= STABLE_FRAMES:
                active_mode = candidate_mode
            changed = active_mode != previous_mode

            # --- Движение курсора (в режимах MOVE и DRAG) ---
            if active_mode in ("MOVE", "DRAG") and raw_mode in ("MOVE", "DRAG"):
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

            # --- Действия мыши ---
            now = time.monotonic()
            if ENABLE_CLICK:
                if dragging and active_mode != "DRAG":
                    pyautogui.mouseUp()                       # отпускаем кнопку
                    dragging = False

                if changed:                                   # действие только в момент смены жеста
                    if active_mode == "DRAG":
                        pyautogui.mouseDown()                 # зажимаем кнопку
                        dragging = True
                    elif active_mode == "CLICK" and now - last_action_time > ACTION_COOLDOWN:
                        pyautogui.click()
                        last_action_time = now
                    elif active_mode == "DOUBLE" and now - last_action_time > ACTION_COOLDOWN:
                        pyautogui.doubleClick()
                        last_action_time = now

            # --- Подсказки на экране ---
            color = COLORS[active_mode]
            cv2.circle(frame, (int(index_tip.x * w), int(index_tip.y * h)), 12, color, -1)
            label = f"Mode: {active_mode}" + ("  (HOLDING)" if dragging else "")
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        else:
            # Руки нет в кадре: обязательно отпускаем кнопку, иначе она "залипнет"
            if dragging:
                pyautogui.mouseUp()
                dragging = False
            active_mode = candidate_mode = "STOP"
            candidate_count = 0
            cv2.putText(frame, "No hand", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Air Mouse", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if keyboard.is_pressed('esc'):
            break

except pyautogui.FailSafeException:
    print("Stopped: cursor reached the screen corner (fail-safe).")

finally:
    if dragging:
        pyautogui.mouseUp()          # на выходе тоже отпускаем кнопку
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()