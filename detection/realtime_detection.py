
from pathlib import Path
import time
import cv2
from datetime import datetime
from tkinter import Tk, filedialog
from ultralytics import YOLO


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "AI_Industrial_Worker_Safety"
)

PPE_MODEL_PATH = BASE_DIR / "models" / "ppe_model.pt"
FALL_MODEL_PATH = BASE_DIR / "models" / "fall_model.pt"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# SETTINGS
# =========================================================

PPE_CONFIDENCE = 0.25
FALL_CONFIDENCE = 0.30

FALL_CONFIRM_FRAMES = 3
IMG_SIZE = 640

FALL_CLASSES = {
    "fall detected",
    "fallen",
    "fall",
    "falling"
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalize(name):

    return (
        str(name)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def choose_video():

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:

        selected = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*")
            ]
        )

    finally:

        root.destroy()

    return Path(selected) if selected else None


def choose_source():

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:

        return filedialog.askyesnocancel(
            "Select Detection Source",
            "YES = Live Webcam\nNO = Select Video\nCANCEL = Exit"
        )

    finally:

        root.destroy()


def draw_label(frame, box, label, confidence, color):

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        frame,
        f"{label} {confidence:.0%}",
        (x1, max(22, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA
    )


# =========================================================
# MAIN
# =========================================================

def main():

    if not PPE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"PPE model not found:\n{PPE_MODEL_PATH}"
        )

    if not FALL_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Fall model not found:\n{FALL_MODEL_PATH}"
        )

    # Choose webcam or video.

    choice = choose_source()

    if choice is None:
        print("Application cancelled.")
        return

    if choice is True:

        source = 0
        source_name = "webcam"

    else:

        video_path = choose_video()

        if video_path is None:
            print("No video selected.")
            return

        source = str(video_path)
        source_name = video_path.stem

    print("Loading PPE model...")
    ppe_model = YOLO(str(PPE_MODEL_PATH))

    print("Loading Fall model...")
    fall_model = YOLO(str(FALL_MODEL_PATH))

    print("PPE classes:", ppe_model.names)
    print("Fall classes:", fall_model.names)

    # Open webcam or video.

    if source_name == "webcam":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Unable to open webcam or selected video."
        )

    if source_name == "webcam":

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not (0 < fps <= 120):
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = (
        RESULTS_DIR
        / f"{source_name}_safety_result_{timestamp}.mp4"
    )

    writer = None

    if source_name != "webcam":

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            cap.release()

            raise RuntimeError(
                "Unable to create output video."
            )

    frame_count = 0
    fall_streak = 0
    fall_alert_active = False

    total_falls = 0
    total_ppe_alerts = 0

    previous_time = time.time()

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            output = frame.copy()

            workers = 0
            ppe_alert = False
            fallen = False

            # ---------------------------------------------
            # PPE DETECTION
            # ---------------------------------------------

            ppe_results = ppe_model.predict(
                source=frame,
                conf=PPE_CONFIDENCE,
                imgsz=IMG_SIZE,
                verbose=False
            )

            for result in ppe_results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    class_id = int(box.cls[0].item())

                    confidence = float(
                        box.conf[0].item()
                    )

                    name = normalize(
                        result.names[class_id]
                    )

                    coordinates = tuple(
                        map(int, box.xyxy[0].tolist())
                    )

                    color = (180, 180, 180)

                    if name == "person":

                        workers += 1
                        color = (255, 200, 0)

                    elif name in (
                        "hardhat",
                        "mask",
                        "safety vest"
                    ):

                        color = (0, 220, 0)

                    elif name in (
                        "no hardhat",
                        "no mask",
                        "no safety vest",
                        "no vest"
                    ):

                        ppe_alert = True
                        color = (0, 0, 255)

                    else:
                        continue

                    draw_label(
                        output,
                        coordinates,
                        name.upper(),
                        confidence,
                        color
                    )

            # ---------------------------------------------
            # FALL DETECTION
            # ---------------------------------------------

            fall_results = fall_model.predict(
                source=frame,
                conf=FALL_CONFIDENCE,
                imgsz=IMG_SIZE,
                verbose=False
            )

            for result in fall_results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    class_id = int(box.cls[0].item())

                    confidence = float(
                        box.conf[0].item()
                    )

                    name = normalize(
                        result.names[class_id]
                    )

                    if name in FALL_CLASSES:

                        fallen = True

                        coordinates = tuple(
                            map(int, box.xyxy[0].tolist())
                        )

                        draw_label(
                            output,
                            coordinates,
                            "FALL DETECTED",
                            confidence,
                            (0, 0, 255)
                        )

            # ---------------------------------------------
            # FALL CONFIRMATION
            # ---------------------------------------------

            if fallen:
                fall_streak += 1
            else:
                fall_streak = 0

            fall_alert = (
                fall_streak >= FALL_CONFIRM_FRAMES
            )

            if fall_alert:

                if not fall_alert_active:

                    total_falls += 1

                    print(
                        "FALL ALERT - Frame:",
                        frame_count
                    )

                fall_alert_active = True

            else:

                fall_alert_active = False

            if ppe_alert:
                total_ppe_alerts += 1

            # ---------------------------------------------
            # OVERALL STATUS
            # ---------------------------------------------

            if fall_alert:

                status = "FALL ALERT"
                status_color = (0, 0, 255)

            elif ppe_alert:

                status = "PPE ALERT"
                status_color = (0, 165, 255)

            else:

                status = "MONITORING"
                status_color = (0, 200, 0)

            # ---------------------------------------------
            # SUMMARY
            # ---------------------------------------------

            cv2.rectangle(
                output,
                (0, 0),
                (width, 45),
                (25, 25, 25),
                -1
            )

            cv2.putText(
                output,
                f"SAFEVISION | {status}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                output,
                f"Workers: {workers}",
                (12, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.putText(
                output,
                f"Fall Alert: {'YES' if fall_alert else 'NO'}",
                (12, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                status_color,
                2
            )

            current_time = time.time()

            current_fps = 1.0 / max(
                current_time - previous_time,
                0.001
            )

            previous_time = current_time

            cv2.putText(
                output,
                f"FPS: {current_fps:.1f}",
                (max(10, width - 150), height - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # ---------------------------------------------
            # DISPLAY AND SAVE
            # ---------------------------------------------

            cv2.imshow(
                "SafeVision - Press Q to stop",
                output
            )

            if writer is not None:
                writer.write(output)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("Detection stopped.")
                break

    finally:

        cap.release()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

    print("\nPROCESSING COMPLETED")
    print("Frames processed:", frame_count)
    print("Confirmed fall events:", total_falls)
    print("Frames with PPE alerts:", total_ppe_alerts)

    if writer is not None:
        print("Output saved:", output_path)


if __name__ == "__main__":

    main()
