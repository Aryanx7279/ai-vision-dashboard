import cv2
import torch
from fer import FER
import time
from collections import Counter, deque

# ✅ Load Better YOLOv8 Nano
yolo = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)  # replace with YOLOv8 below if installed
# If YOLOv8 installed, use:
# from ultralytics import YOLO
# yolo = YOLO("yolov8n.pt")

emotion_detector = FER(mtcnn=True)

# ✅ Rolling memory for smoothing (last 10 predictions)
emotion_buffer = deque(maxlen=10)
object_buffer = deque(maxlen=10)

cap = cv2.VideoCapture(0)

frame_skip = 8  # Process only 1 in every 8 frames
frame_count = 0

print("🎥 Webcam AI Started — Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # ✅ Skip frames to avoid fast flicker
    if frame_count % frame_skip != 0:
        cv2.imshow("AI Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # ✅ Downscale for speed
    small = cv2.resize(frame, (320, 240))

    # ✅ Emotion detection
    try:
        emotion = emotion_detector.detect_emotions(small)
        if emotion:
            dominant = max(emotion[0]["emotions"], key=emotion[0]["emotions"].get)
            emotion_buffer.append(dominant)
    except:
        pass

    # ✅ Object detection
    results = yolo(small)
    dets = results.pandas().xyxy[0]
    if len(dets) > 0:
        most_common_object = Counter(dets["name"]).most_common(1)[0][0]
        object_buffer.append(most_common_object)

    # ✅ Smooth output (majority vote)
    if len(emotion_buffer) > 0:
        final_emotion = Counter(emotion_buffer).most_common(1)[0][0]
    else:
        final_emotion = "Detecting..."

    if len(object_buffer) > 0:
        final_object = Counter(object_buffer).most_common(1)[0][0]
    else:
        final_object = "Detecting..."

    # ✅ Display on screen
    cv2.putText(frame, f"Emotion: {final_emotion}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, f"Object: {final_object}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.imshow("AI Webcam", frame)

    # ✅ Delay to stabilize UI
    time.sleep(0.2)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Webcam closed")
