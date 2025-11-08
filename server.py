# server.py
import os, tempfile, subprocess, base64, json, asyncio, time
from fastapi import FastAPI, UploadFile, File, Form, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from collections import Counter, deque
import cv2

# ML imports for webcam
from fer import FER
import torch

from ml_video_pipeline_universal import process_video_with_ml, write_preview_clip

app = FastAPI(title="AI Video Analysis API (Fast)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# Serve preview clips
CLIPS_DIR = os.path.join(os.path.dirname(__file__), "clips")
os.makedirs(CLIPS_DIR, exist_ok=True)
app.mount("/clips", StaticFiles(directory=CLIPS_DIR), name="clips")

# Webcam ML models (lazy initialization)
_emotion_detector = None
_yolo_model = None
_emo_buf = deque(maxlen=10)
_obj_buf = deque(maxlen=10)

def _load_yolo():
    """Load YOLO model for object detection"""
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            _yolo_model = YOLO("yolov8n.pt")
            _yolo_model.__is_v8__ = True
        except Exception:
            _yolo_model = torch.hub.load("ultralytics/yolov5", "yolov5n", pretrained=True)
            _yolo_model.__is_v8__ = False
    return _yolo_model

def _get_yolo_names():
    """Get YOLO class names"""
    yolo = _load_yolo()
    return yolo.model.names if getattr(yolo, "__is_v8__", False) else yolo.names

def _get_emotion_detector():
    """Get emotion detector (lazy initialization)"""
    global _emotion_detector
    if _emotion_detector is None:
        _emotion_detector = FER(mtcnn=False)  # mtcnn=False = MUCH faster
    return _emotion_detector


@app.get("/")
def home():
    return {
        "status": "ok", 
        "message": "Backend running", 
        "clips_base": "/clips",
        "ws_endpoint": "/ws/live"
    }


def _yt_download(url: str, out_path: str) -> bool:
    """
    Download *fast* by capping to <=360p and merging into MP4.
    """
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=360]+bestaudio/best[height<=360]",
        "--merge-output-format", "mp4",
        "--no-playlist",
        url,
        "-o", out_path
    ]
    print("▶️ yt-dlp:", " ".join(cmd))
    r = subprocess.run(cmd, shell=False)
    return r.returncode == 0 and os.path.exists(out_path)


@app.post("/analyze_youtube")
async def analyze_youtube(url: str = Form(...)):
    try:
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "yt.mp4")

        if not _yt_download(url, src):
            return JSONResponse({"error": "YouTube download failed"}, status_code=500)

        # 🚀 Fast ML pipeline
        result = process_video_with_ml(src, max_seconds=60, frame_stride=20)

        # 12s preview clip
        clip_abs = write_preview_clip(src, CLIPS_DIR, seconds=12)
        clip_rel = "/clips/" + os.path.basename(clip_abs)

        return JSONResponse({**result, "clip_url": clip_rel, "source": url})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/analyze_upload")
async def analyze_upload(file: UploadFile = File(...)):
    try:
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, file.filename)
        with open(src, "wb") as f:
            f.write(await file.read())

        result = process_video_with_ml(src, max_seconds=60, frame_stride=20)
        clip_abs = write_preview_clip(src, CLIPS_DIR, seconds=12)
        clip_rel = "/clips/" + os.path.basename(clip_abs)

        return JSONResponse({**result, "clip_url": clip_rel, "source": f"upload:{file.filename}"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.websocket("/ws/live")
async def live_webcam_ws(ws: WebSocket):
    """
    WebSocket endpoint for live webcam analysis.
    Provides real-time emotion and object detection from webcam feed.
    """
    await ws.accept()
    print("✅ WebSocket client connected")

    # Try to open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await ws.send_text(json.dumps({"error": "Webcam not available"}))
        await ws.close()
        return

    SEND_INTERVAL = 0.12  # Send frame every ~120ms
    DETECT_INTERVAL = 0.15  # Run ML detection every ~150ms

    last_send = 0
    last_detect = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()

            # RUN ML at fixed rate
            if now - last_detect >= DETECT_INTERVAL:
                last_detect = now

                small = cv2.resize(frame, (320, 240))

                # EMOTION DETECTION
                try:
                    emotion_detector = _get_emotion_detector()
                    result = emotion_detector.detect_emotions(small)
                    if result:
                        dominant = max(result[0]["emotions"], key=result[0]["emotions"].get)
                        _emo_buf.append(dominant)
                except Exception as e:
                    print(f"Emotion detection error: {e}")
                    pass

                # OBJECT DETECTION
                try:
                    names = _get_yolo_names()
                    objects = []

                    yolo = _load_yolo()
                    if getattr(yolo, "__is_v8__", False):
                        rs = yolo.predict(small, imgsz=320, verbose=False)
                        for r in rs:
                            for b in r.boxes:
                                objects.append(names[int(b.cls.item())])
                    else:
                        r = yolo(small, size=320)
                        objects = list(r.pandas().xyxy[0]["name"].values)

                    if objects:
                        _obj_buf.append(Counter(objects).most_common(1)[0][0])
                except Exception as e:
                    print(f"Object detection error: {e}")
                    pass

            # SEND FRAME at fixed rate
            if now - last_send >= SEND_INTERVAL:
                last_send = now

                disp = cv2.resize(frame, (640, 360))
                ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                b64 = base64.b64encode(buf).decode("utf-8")

                emo = Counter(_emo_buf).most_common(1)[0][0] if _emo_buf else "Detecting..."
                obj = Counter(_obj_buf).most_common(1)[0][0] if _obj_buf else "Detecting..."

                await ws.send_text(json.dumps({
                    "emotion": emo,
                    "object": obj,
                    "frame": b64
                }))

            await asyncio.sleep(0)

    except Exception as e:
        print(f"❌ WebSocket error: {e}")

    finally:
        cap.release()
        print("❌ WebSocket closed")


if __name__ == "__main__":
    import uvicorn
    print("🚀 API on http://127.0.0.1:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
