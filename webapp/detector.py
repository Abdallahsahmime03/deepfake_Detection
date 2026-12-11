"""Inference pipeline used by the web app:
validate file -> detect & crop face (OpenCV) -> preprocess -> predict -> Grad-CAM."""
import base64
from dataclasses import dataclass, field

import cv2

import config  # sets KERAS_BACKEND before keras is imported
import keras

from config import MODEL_CONFIGS, MODELS_DIR
from preprocessing.face_detection import (DetectionError, FaceDetector, crop_face,
                                          preprocess_face, validate_and_decode)
from training.gradcam import GradCAM, overlay


@dataclass
class FaceResult:
    box: tuple
    label: str
    score_fake: float
    confidence: float
    face_b64: str = ""
    gradcam_b64: str = ""


@dataclass
class Analysis:
    faces: list = field(default_factory=list)
    annotated_b64: str = ""


def to_b64(img_rgb):
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(enc).decode()


class DeepfakeDetector:
    def __init__(self, model_name="cnn"):
        self.model_name = model_name
        self.model = keras.models.load_model(MODELS_DIR / f"{model_name}.keras")
        self.img_size = self.model.input_shape[1]          # 128 (v1, v2) or 192 (v3): read from the model itself
        self.cam = GradCAM(self.model)
        self.faces = FaceDetector()

    def analyze(self, filename, data, assume_face=False):
        bgr = validate_and_decode(filename, data)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes = self.faces.detect(bgr)
        whole = (0, 0, rgb.shape[1], rgb.shape[0])
        if not boxes:
            if not assume_face:
                raise DetectionError("No usable face was detected in the image. Please submit a "
                                     "clear, front-facing photo of a face.")
            boxes = [whole]  # the image is already a face crop
        result = Analysis()
        annotated = rgb.copy()
        for box in boxes:
            crop = rgb if box == whole else crop_face(rgb, box)
            face = preprocess_face(crop, self.img_size)
            heat, score = self.cam.heatmap(face)
            label = "fake" if score >= 0.5 else "real"
            conf = score if label == "fake" else 1 - score
            face_u8 = face.astype("uint8")
            result.faces.append(FaceResult(box, label, score, conf, to_b64(face_u8),
                                           to_b64(overlay(face_u8, heat))))
            x, y, w, h = box
            color = (220, 40, 40) if label == "fake" else (40, 180, 70)
            t = max(2, rgb.shape[1] // 300)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, t)
            cv2.putText(annotated, f"{label.upper()} {conf:.0%}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.6, rgb.shape[1] / 900), color, t)
        result.annotated_b64 = to_b64(annotated)
        return result
