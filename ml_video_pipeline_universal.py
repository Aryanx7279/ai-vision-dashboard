# ml_video_pipeline_universal.py
import os
import cv2
from collections import Counter

from fer import FER
import torch

# ---------------- Models (fast CPU setup) ----------------

def _load_yolo():
    """
    Use YOLOv5n via torch.hub (very fast on CPU).
    """
    model = torch.hub.load("ultralytics/yolov5", "yolov5n", pretrained=True)
    model.__is_v8__ = False
    return model

# FER with mtcnn=False is much faster on CPU
_emotion = FER(mtcnn=False)
_yolo = _load_yolo()


def _yolo_detect(frame_bgr):
    """
    Return list of class names (YOLOv5n).
    """
    r = _yolo(frame_bgr, size=320)
    return list(r.pandas().xyxy[0]["name"].values)

# ---------------- Core Pipeline ----------------

def process_video_with_ml(
    video_path: str,
    max_seconds: int = 60,
    frame_stride: int = 20,   # sample every 20th frame (faster)
    resize_hw=(180, 240)      # H, W (smaller = faster)
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    limit = int(min(max_seconds * fps, total_frames or 9_000_000))

    H, W = resize_hw
    sampled = 0
    emos = []
    objs = Counter()

    i = 0
    while i < limit:
        ok, frame = cap.read()
        if not ok:
            break

        if i % frame_stride == 0:
            small = cv2.resize(frame, (W, H))

            # Emotions (fast)
            try:
                e = _emotion.detect_emotions(small)
                if e:
                    dom = max(e[0]["emotions"], key=e[0]["emotions"].get)
                    emos.append(dom)
            except Exception:
                pass

            # Objects (fast)
            try:
                for name in _yolo_detect(small):
                    objs[name] += 1
            except Exception:
                pass

            sampled += 1

        i += 1

    cap.release()
    emo_summary = Counter(emos)

    # simple heuristic for genre
    if emo_summary.get("happy", 0) > 8:
        genre = "Entertainment / Music / Comedy"
    elif emo_summary.get("angry", 0) > 6 or emo_summary.get("fear", 0) > 6:
        genre = "Action / Horror / Thriller"
    else:
        genre = "General / Mixed"

    return {
        "frames_total": total_frames,
        "frames_sampled": sampled,
        "emotion_summary": dict(emo_summary),
        "object_summary": dict(objs),
        "predicted_genre": genre,
        "note": f"Fast mode: every {frame_stride}th frame, {W}x{H}, YOLOv5n, FER mtcnn=False",
    }

# ---------------- Preview Writer ----------------

def write_preview_clip(src_path: str, out_dir: str, seconds: int = 12) -> str:
    """
    Write first N seconds from src_path to mp4 in out_dir and return absolute file path.
    """
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames_to_write = int(seconds * fps)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

    out_path = os.path.join(out_dir, "yt_clip.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    i = 0
    while i < frames_to_write:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        i += 1

    out.release()
    cap.release()
    return out_path
