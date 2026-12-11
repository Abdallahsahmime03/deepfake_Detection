"""Grad-CAM: highlights the image regions that drive the 'fake' score."""
import cv2
import numpy as np
import keras

from training.models import GRADCAM_LAYER


class GradCAM:
    def __init__(self, model, layer_name=None):
        layer_name = layer_name or GRADCAM_LAYER.get(model.name)
        self.grad_model = keras.Model(model.inputs,
                                      [model.get_layer(layer_name).output, model.output])
        self.backend = keras.backend.backend()

    def _conv_and_grads(self, x):
        if self.backend == "torch":
            import torch
            with torch.enable_grad():
                conv, pred = self.grad_model(keras.ops.convert_to_tensor(x))
                grads = torch.autograd.grad(pred[:, 0].sum(), conv)[0]
            return conv.detach().cpu().numpy(), grads.cpu().numpy(), pred.detach().cpu().numpy()
        if self.backend == "tensorflow":
            import tensorflow as tf
            with tf.GradientTape() as tape:
                conv, pred = self.grad_model(x)
                score = pred[:, 0]
            grads = tape.gradient(score, conv)
            return conv.numpy(), grads.numpy(), pred.numpy()
        raise NotImplementedError(f"Grad-CAM not implemented for backend {self.backend}")

    def heatmap(self, img):
        """img: (H, W, 3) float32 in [0, 255] at model input size. Returns heatmap in [0,1] and score."""
        conv, grads, pred = self._conv_and_grads(img[None].astype("float32"))
        weights = grads[0].mean(axis=(0, 1))              # global-average-pooled gradients
        cam = np.maximum((conv[0] * weights).sum(-1), 0)  # ReLU
        cam = cam / (cam.max() + 1e-8)
        return cam, float(pred[0, 0])


def overlay(img_rgb_uint8, cam, alpha=0.4):
    h, w = img_rgb_uint8.shape[:2]
    cam = cv2.resize(cam, (w, h))
    color = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return (img_rgb_uint8 * (1 - alpha) + color * alpha).astype("uint8")
