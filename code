import cv2
import pytesseract
import pyttsx3
import threading
from ultralytics import YOLO

# Set Tesseract-OCR path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load YOLOv8 Model
model = YOLO("yolov8n.pt")

# Initialize voice engines
engine_text = pyttsx3.init()
engine_object = pyttsx3.init()

# Set voices
voices = engine_text.getProperty('voices')
engine_text.setProperty('voice', voices[0].id)
engine_object.setProperty('voice', voices[1].id)

# Open Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

KNOWN_WIDTH = 50  # cm
FOCAL_LENGTH = 600
CM_TO_FEET = 0.0328

def estimate_distance(object_width_in_pixels):
    if object_width_in_pixels == 0:
        return None
    distance_cm = (KNOWN_WIDTH * FOCAL_LENGTH) / object_width_in_pixels
    return distance_cm * CM_TO_FEET

def speak(engine, text):
    threading.Thread(target=lambda: (engine.say(text), engine.runAndWait()), daemon=True).start()

mode = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    key = cv2.waitKey(1) & 0xFF
    if key in [ord('r'), ord('R')]:
        mode = 'read'
    elif key in [ord('t'), ord('T')]:
        mode = 'track'
    elif key in [ord('q'), ord('Q')]:
        break

    frame_display = frame.copy()

    if mode == 'read':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        detected_text = pytesseract.image_to_string(binary).strip()
        if detected_text:
            cv2.putText(frame_display, detected_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            print("Detected Text:", detected_text)
            speak(engine_text, f"Text detected: {detected_text}")

    elif mode == 'track':
        small_frame = cv2.resize(frame, (320, 240))
        results = model(small_frame, conf=0.5)
        frame_height, frame_width, _ = frame.shape

        objects_info = []

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0] * 2)
                object_width = x2 - x1
                center_x = (x1 + x2) // 2
                distance = estimate_distance(object_width)

                side = "center"
                if center_x < frame_width * 0.4:
                    side = "left"
                elif center_x > frame_width * 0.6:
                    side = "right"

                objects_info.append((label, distance, side))

                cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                distance_text = f"{distance:.1f} ft" if distance else "Unknown"
                cv2.putText(frame_display, f"{label} ({distance_text})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if objects_info:
            # Sort by distance
            objects_info = [obj for obj in objects_info if obj[1] is not None]
            objects_info.sort(key=lambda x: x[1])

            spoken = set()
            for label, distance, side in objects_info:
                if (label, side) not in spoken:
                    print(f"{label} detected on the {side} side at {distance:.1f} ft")
                    speak(engine_object, f"{label} on the {side} side at {distance:.1f} feet")
                    spoken.add((label, side))

    cv2.imshow(f"Mode: {mode.upper() if mode else 'None'} - Press 'r' for OCR, 't' for Tracking, 'q' to Quit", frame_display)

cap.release()
cv2.destroyAllWindows(
