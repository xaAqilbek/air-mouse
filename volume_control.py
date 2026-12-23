import math
import os
import time
from ctypes import POINTER, cast

import cv2
import keyboard
import mediapipe as mp
from comtypes import CLSCTX_ALL
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# ---------- Настройки ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

MIN_RATIO = 0.15    # расстояние между пальцами (в долях ладони), при котором громкость = 0
MAX_RATIO = 1.0     # расстояние, при котором громкость максимальная
MAX_VOLUME = 0.8    # потолок громкости (0.8 = 80%), для первых тестов безопаснее для ушей
SMOOTH = 0.25       # плавность: меньше = плавнее, но медленнее реагирует


def get_volume_control():
    """Возвращает объект, через который можно читать и менять громкость Windows."""
    speakers = AudioUtilities.GetSpeakers()
    if hasattr(speakers, "EndpointVolume"):          # новые версии pycaw
        return speakers.EndpointVolume
    interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)  # старые версии
    return cast(interface, POINTER(IAudioEndpointVolume))


volume = get_volume_control()
level = volume.GetMasterVolumeLevelScalar()   # текущая громкость: число от 0.0 до 1.0
last_sent = level                             # последнее значение, которое мы отправили в Windows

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

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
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

        status = "No hand"
        ratio = None

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            wrist, thumb, index = hand[0], hand[4], hand[8]
            middle_base = hand[9]
            pinky_up = hand[20].y < hand[18].y         # мизинец поднят = громкость зафиксирована

            # Расстояние между кончиками пальцев, измеренное в "ладонях"
            hand_size = math.hypot(wrist.x - middle_base.x, wrist.y - middle_base.y)
            dist = math.hypot(thumb.x - index.x, thumb.y - index.y)
            ratio = dist / hand_size if hand_size > 0 else 0

            # Превращаем расстояние в громкость от 0 до MAX_VOLUME
            p = (ratio - MIN_RATIO) / (MAX_RATIO - MIN_RATIO)
            p = min(max(p, 0.0), 1.0)
            target = p * MAX_VOLUME

            if pinky_up:
                status = "LOCKED"
            else:
                status = "ACTIVE"
                level += (target - level) * SMOOTH       # плавно идём к цели
                if abs(level - last_sent) >= 0.01:       # отправляем, только если изменилось на 1%+
                    volume.SetMasterVolumeLevelScalar(level, None)
                    last_sent = level

            # Рисуем линию между пальцами
            p1 = (int(thumb.x * w), int(thumb.y * h))
            p2 = (int(index.x * w), int(index.y * h))
            color = (0, 255, 0) if status == "ACTIVE" else (0, 165, 255)
            cv2.line(frame, p1, p2, color, 3)
            cv2.circle(frame, p1, 10, color, -1)
            cv2.circle(frame, p2, 10, color, -1)

        # Шкала громкости слева
        bar_top, bar_bottom = 100, 400
        fill_y = int(bar_bottom - (bar_bottom - bar_top) * level)
        cv2.rectangle(frame, (30, bar_top), (60, bar_bottom), (255, 255, 255), 2)
        cv2.rectangle(frame, (30, fill_y), (60, bar_bottom), (0, 255, 0), -1)
        cv2.putText(frame, f"{int(level * 100)}%", (20, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if ratio is not None:
            cv2.putText(frame, f"ratio: {ratio:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Volume Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if keyboard.is_pressed('esc'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()