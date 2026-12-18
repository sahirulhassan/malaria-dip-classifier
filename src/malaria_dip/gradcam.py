"""Grad-CAM visual explainability for fine-tuned MobileNetV2."""

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNetV2

IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class MobileNetGradCAM:
    """Compute Grad-CAM heatmaps on the final convolutional block of MobileNetV2."""

    def __init__(self, model: MobileNetV2, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        target_layer: torch.nn.Module = self.model.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(
        self, _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self.activations = output.detach()

    def _save_gradient(
        self,
        _module: torch.nn.Module,
        _grad_input: tuple[torch.Tensor, ...] | torch.Tensor,
        grad_output: tuple[torch.Tensor, ...] | torch.Tensor,
    ) -> None:
        tensor_out = grad_output[0] if isinstance(grad_output, tuple) else grad_output
        self.gradients = tensor_out.detach()

    def predict_with_cam(
        self, rgb: np.ndarray, cell_mask: np.ndarray | None = None
    ) -> tuple[int, float, np.ndarray]:
        """Return (predicted_class, prob_parasitized, rgb_gradcam_overlay)."""
        self.model.eval()
        pil_img = Image.fromarray(rgb)
        tensor = IMAGENET_TRANSFORM(pil_img).unsqueeze(0).to(self.device)  # type: ignore[union-attr]
        tensor.requires_grad_(True)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)
        prob_parasitized = float(probs[0, 1].item())
        pred_class = int(torch.argmax(probs, dim=1).item())

        self.model.zero_grad()
        # Highlight evidence for Parasitized class (index 1)
        logits[0, 1].backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1)).squeeze(0).cpu().numpy()

        cam_max = float(cam.max())
        if cam_max > 0:
            cam = cam / cam_max

        h, w = rgb.shape[:2]
        cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        if cell_mask is not None:
            cam_resized = cam_resized * cell_mask.astype(np.float32)

        heatmap_bgr = cv2.applyColorMap(
            np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.58, heatmap_rgb, 0.42, 0)
        if cell_mask is not None:
            overlay[~cell_mask] = 0

        return pred_class, prob_parasitized, overlay
