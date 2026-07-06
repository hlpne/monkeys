from __future__ import annotations

import argparse
import platform
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
HAND_MODEL_PATH = DATA_DIR / "gesture_recognizer.task"
FACE_MODEL_PATH = DATA_DIR / "face_landmarker.task"

MONKEYS = {
    "neutral": DATA_DIR / "love_monkey.png",
    "scared": DATA_DIR / "heart_monkey.png",
    "idea": DATA_DIR / "idea_monkey.png",
    "scheming": DATA_DIR / "sneaky_monkey.png",
}

MONKEY_LABELS = {
    "neutral": "love / finger heart",
    "scared": "heart / mouth open",
    "idea": "idea / finger up",
    "scheming": "sneaky / closed grin",
}

MANUAL_KEYS = {
    ord("1"): "neutral",
    ord("2"): "scared",
    ord("3"): "idea",
    ord("4"): "scheming",
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def fit_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    resized = cv2.resize(
        image,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((target_h, target_w, 3), 24, dtype=np.uint8)
    new_h, new_w = resized.shape[:2]
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def load_monkeys(size: tuple[int, int]) -> dict[str, np.ndarray]:
    monkeys = {}
    for name, path in MONKEYS.items():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not load {path}")
        monkeys[name] = fit_image(image, size)
    return monkeys


def draw_label(image: np.ndarray, lines: list[str], scale: float = 0.68) -> None:
    y = 32
    for line in lines:
        cv2.putText(image, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(38 * scale)


def distance(a: object, b: object) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


def palm_size(hand: list[object]) -> float:
    return max(distance(hand[0], hand[9]), distance(hand[5], hand[17]), 0.001)


def finger_extended(hand: list[object], tip: int, pip: int) -> bool:
    wrist = hand[0]
    return distance(hand[tip], wrist) > distance(hand[pip], wrist) * 1.12


def classify_gesture(
    hands: list[list[object]],
    face: dict[str, float],
) -> tuple[str, float, str]:
    if not hands:
        return "neutral", 0.0, "no hands"

    scales = [palm_size(hand) for hand in hands]
    index_up = []
    index_down = []
    pinches = []

    for hand, scale in zip(hands, scales):
        index_is_extended = finger_extended(hand, 8, 6)
        other_fingers = [finger_extended(hand, tip, pip) for tip, pip in ((12, 10), (16, 14), (20, 18))]
        index_up.append(index_is_extended and hand[8].y < hand[6].y - scale * 0.22 and not any(other_fingers))
        index_down.append(index_is_extended and hand[8].y > hand[6].y + scale * 0.18)
        pinches.append(distance(hand[4], hand[8]) / scale)

    if len(hands) == 1:
        if index_up[0]:
            return "idea", 1.0, "index up"
        if pinches[0] < 0.48:
            return "neutral", min(1.0, (0.60 - pinches[0]) / 0.35), "finger heart"
        return "neutral", 0.25, "one hand"

    hand_gap = distance(hands[0][9], hands[1][9]) / ((scales[0] + scales[1]) / 2)
    hands_together = hand_gap < 2.25

    if any(index_up):
        return "idea", 0.95, "index up"
    if hands_together:
        if face:
            jaw = face["jaw"]
            wide = face["wide"]
            squint = face["squint"]
            smile = face["smile"]
            scared_score = jaw * 0.70 + wide * 0.30
            sneaky_score = smile * 0.45 + squint * 0.35 + (1.0 - jaw) * 0.20

            if jaw >= 0.28 and scared_score >= sneaky_score * 0.82:
                return "scared", scared_score, "open mouth + wide eyes"
            return "scheming", sneaky_score, "closed grin + squint"

        if any(index_down):
            return "scheming", 0.55, "hands + finger down"
        return "scared", 0.45, "clasped hands / no face"
    if min(pinches) < 0.48:
        return "neutral", 0.75, "finger heart"
    return "neutral", 0.2, "hands apart"


def draw_hands(image: np.ndarray, hands: list[list[object]]) -> None:
    height, width = image.shape[:2]
    for hand in hands:
        points = [(int(point.x * width), int(point.y * height)) for point in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, points[start], points[end], (70, 220, 255), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, 3, (40, 90, 255), -1, cv2.LINE_AA)


def dominant_recent(values: deque[str]) -> str:
    return Counter(values).most_common(1)[0][0] if values else "neutral"


def build_recognizers() -> tuple[object, object]:
    if mp is None:
        raise RuntimeError("MediaPipe is not installed. Run: python -m pip install mediapipe")
    for model_path in (HAND_MODEL_PATH, FACE_MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")

    hand_options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    face_options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.45,
        min_face_presence_confidence=0.45,
        min_tracking_confidence=0.45,
        output_face_blendshapes=True,
    )
    hand_recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(hand_options)
    face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(face_options)
    return hand_recognizer, face_landmarker


def recognize_frame(
    hand_recognizer: object,
    face_landmarker: object,
    frame: np.ndarray,
    timestamp_ms: int,
) -> tuple[list[list[object]], dict[str, float], list[object]]:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    hand_result = hand_recognizer.recognize_for_video(mp_image, timestamp_ms)
    face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

    if not face_result.face_blendshapes:
        return hand_result.hand_landmarks, {}, []

    blendshapes = {
        category.category_name: float(category.score)
        for category in face_result.face_blendshapes[0]
    }
    face = {
        "jaw": blendshapes.get("jawOpen", 0.0),
        "wide": (blendshapes.get("eyeWideLeft", 0.0) + blendshapes.get("eyeWideRight", 0.0)) / 2,
        "squint": (blendshapes.get("eyeSquintLeft", 0.0) + blendshapes.get("eyeSquintRight", 0.0)) / 2,
        "smile": (blendshapes.get("mouthSmileLeft", 0.0) + blendshapes.get("mouthSmileRight", 0.0)) / 2,
    }
    return hand_result.hand_landmarks, face, face_result.face_landmarks[0]


def draw_face_features(image: np.ndarray, landmarks: list[object]) -> None:
    if not landmarks:
        return
    height, width = image.shape[:2]
    for index in (13, 14, 33, 133, 145, 159, 263, 362, 374, 386):
        point = landmarks[index]
        center = (int(point.x * width), int(point.y * height))
        cv2.circle(image, center, 3, (255, 120, 80), -1, cv2.LINE_AA)


def camera_backends(name: str) -> list[tuple[str, int]]:
    backends = {
        "any": [("any", cv2.CAP_ANY)],
        "dshow": [("dshow", cv2.CAP_DSHOW)],
        "msmf": [("msmf", cv2.CAP_MSMF)],
    }
    if name != "auto":
        return backends[name]
    if platform.system() == "Windows":
        return [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF), ("any", cv2.CAP_ANY)]
    return [("any", cv2.CAP_ANY)]


def open_camera(index: int, backend_name: str) -> tuple[cv2.VideoCapture | None, str]:
    for label, backend in camera_backends(backend_name):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap, label
        cap.release()
    return None, ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control monkey memes with hand gestures.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--width", type=int, default=640, help="Preview width.")
    parser.add_argument("--height", type=int, default=480, help="Preview height.")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "any"), default="auto")
    parser.add_argument("--set-resolution", action="store_true", help="Ask the webcam driver for width and height.")
    parser.add_argument("--mirror", action="store_true", help="Mirror webcam preview.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        hand_recognizer, face_landmarker = build_recognizers()
    except (RuntimeError, FileNotFoundError) as exc:
        print(exc)
        return 1

    cap, backend_label = open_camera(args.camera, args.backend)
    if cap is None:
        hand_recognizer.close()
        face_landmarker.close()
        print(f"Could not open camera {args.camera} with backend {args.backend}")
        return 1

    if args.set_resolution:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    panel_size = (args.width, args.height)
    monkeys = load_monkeys(panel_size)
    mood_history: deque[str] = deque(maxlen=5)
    current_mood = "neutral"
    current_score = 0.0
    gesture_label = "show a gesture"
    hands: list[list[object]] = []
    face: dict[str, float] = {}
    face_landmarks: list[object] = []
    manual_mood: str | None = None
    started_at = time.monotonic()
    last_detection = 0.0

    print(f"Camera {args.camera} opened with {backend_label}. Keys: 1-4 manual, 0 auto, Q/Esc quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read frame from camera.")
                break

            frame = cv2.resize(frame, panel_size)
            if args.mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            if now - last_detection >= 0.08:
                timestamp_ms = int((now - started_at) * 1000)
                try:
                    hands, face, face_landmarks = recognize_frame(
                        hand_recognizer,
                        face_landmarker,
                        frame,
                        timestamp_ms,
                    )
                    mood, current_score, gesture_label = classify_gesture(hands, face)
                    mood_history.append(mood)
                    current_mood = dominant_recent(mood_history)
                except Exception as exc:
                    gesture_label = f"error: {type(exc).__name__}"
                last_detection = now

            shown_mood = manual_mood or current_mood
            preview = frame.copy()
            draw_hands(preview, hands)
            draw_face_features(preview, face_landmarks)
            draw_label(preview, [
                f"gesture: {gesture_label}",
                f"hands: {len(hands)}",
                f"jaw:{face.get('jaw', 0.0):.2f} wide:{face.get('wide', 0.0):.2f}",
                f"smile:{face.get('smile', 0.0):.2f} squint:{face.get('squint', 0.0):.2f}",
                f"mode: {'manual' if manual_mood else 'auto'}",
                f"state: {MONKEY_LABELS[shown_mood]}",
            ])

            monkey = monkeys[shown_mood].copy()
            draw_label(monkey, [f"monkey: {MONKEY_LABELS[shown_mood]}", f"score: {current_score:.2f}"])
            cv2.imshow("Meme ML Monkeys", np.hstack((preview, monkey)))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in MANUAL_KEYS:
                manual_mood = MANUAL_KEYS[key]
            elif key == ord("0"):
                manual_mood = None
    finally:
        cap.release()
        hand_recognizer.close()
        face_landmarker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
