"""Image validation, face detection and face extraction (OpenCV).

Used at detection time on user-submitted images: the training images in
dataset/ are already face crops (256x256), so this module reproduces the same
kind of crop (square, with margin around the face) before prediction.
"""
import cv2
import numpy as np

from config import FACE_MARGIN

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 64


class DetectionError(Exception):
    """Error with a user-friendly message."""


def validate_and_decode(filename, data: bytes):
    """Check format, size and integrity of an uploaded file; return the BGR image."""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if ext not in ALLOWED_EXT:
        raise DetectionError(f"Unsupported format '{ext or '?'}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}.")
    if len(data) == 0:
        raise DetectionError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise DetectionError(f"The file is too large (max {MAX_BYTES // (1024 * 1024)} MB).")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise DetectionError("The file is corrupted or is not a valid image.")
    if min(img.shape[:2]) < MIN_SIDE:
        raise DetectionError(f"The image is too small (minimum {MIN_SIDE}x{MIN_SIDE} pixels).")
    return img


class FaceDetector:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eyes = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    def has_eye(self, gray, box):
        """Verification step: a real face shows at least one eye in its upper part
        (rejects false detections such as clocks or round objects)."""
        x, y, w, h = box
        roi = gray[y:y + int(h * 0.6), x:x + w]
        m = max(8, w // 10)
        return len(self.eyes.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=4, minSize=(m, m))) > 0

    def detect(self, bgr, max_faces=5):
        """Return face boxes (x, y, w, h), largest first."""
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        min_size = max(40, min(gray.shape) // 12)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                              minSize=(min_size, min_size))
        faces = sorted([tuple(map(int, f)) for f in faces], key=lambda f: -f[2] * f[3])
        verified = [f for f in faces if self.has_eye(gray, f)]
        # keep the largest detection even without visible eyes (sunglasses, profile...)
        if not verified and faces:
            verified = faces[:1]
        return verified[:max_faces]


def crop_face(rgb, box, margin=FACE_MARGIN):
    """Square crop centred on the face, enlarged by `margin` (like the dataset crops)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = int(max(w, h) * margin)
    H, W = rgb.shape[:2]
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0 = x0 + pad, y0 + pad
    return rgb[y0:y0 + side, x0:x0 + side]


def preprocess_face(face_rgb, img_size):
    """Resize to the model input size. Normalisation is done inside the model."""
    return cv2.resize(face_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA).astype("float32")
