
from ultralytics import YOLO
import cv2
from pathlib import Path

# Project folder
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Load your trained Stage 5 fall detection model
MODEL_PATH = PROJECT_DIR / "models" / "fall_model.pt"

model = YOLO(str(MODEL_PATH))

print("Fall detection model loaded!")
print("Classes:", model.names)

# Change this to your actual video path
VIDEO_PATH = str(PROJECT_DIR / "results" / "fall_test.mp4")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video could not be opened. Check VIDEO_PATH.")
    exit()

# Track consecutive detections
fall_streak = {}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Track detected falls across video frames
    results = model.track(
        frame,
        conf=0.35,
        iou=0.45,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    output = frame.copy()
    current_tracks = {}

    fall_count = 0

    boxes = results[0].boxes

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if model.names[class_id] != "Fall-Detected":
                continue

            current_tracks[track_id] = (
                fall_streak.get(track_id, 0) + 1
            )

            # Confirm only after 5 consecutive frames
            if current_tracks[track_id] >= 5:

                fall_count += 1

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    output,
                    f"FALL {confidence:.2f}",
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

    fall_streak = current_tracks

    # Status panel
    if fall_count > 0:
        status = "FALL ALERT"
        color = (0, 0, 255)
    else:
        status = "NO FALL DETECTED"
        color = (0, 200, 0)

    cv2.rectangle(
        output, (10, 10), (430, 85), (30, 30, 30), -1
    )

    cv2.putText(
        output, "AI FALL DETECTION",
        (25, 38), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        output, status,
        (25, 68), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, color, 2
    )

    cv2.imshow("Real-Time Fall Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
