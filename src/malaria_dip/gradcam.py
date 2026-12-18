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
    """Thread-safe Grad-CAM on the final convolutional block of MobileNetV2."""

    def __init__(self, model: MobileNetV2, device: torch.device) -> None:
        self.model = model
        self.device = device

    def predict_with_cam(
        self, rgb: np.ndarray, cell_mask: np.ndarray | None = None
    ) -> tuple[int, float, np.ndarray]:
        """Return (predicted_class, prob_parasitized, rgb_gradcam_overlay)."""
        self.model.eval()
        captured_act: list[torch.Tensor] = []
        captured_grad: list[torch.Tensor] = []

        def _fwd_hook(
            _m: torch.nn.Module, _in: tuple[torch.Tensor, ...], out: torch.Tensor
        ) -> None:
            captured_act.append(out.detach())

        def _bwd_hook(
            _m: torch.nn.Module,
            _gin: tuple[torch.Tensor, ...] | torch.Tensor,
            gout: tuple[torch.Tensor, ...] | torch.Tensor,
        ) -> None:
            t_out = gout[0] if isinstance(gout, tuple) else gout
            captured_grad.append(t_out.detach())

        target_layer: torch.nn.Module = self.model.features[-1]
        h_fwd = target_layer.register_forward_hook(_fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

        try:
            pil_img = Image.fromarray(rgb)
            tensor = IMAGENET_TRANSFORM(pil_img).unsqueeze(0).to(self.device)  # type: ignore[union-attr]

            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            prob_parasitized = float(probs[0, 1].item())
            pred_class = int(torch.argmax(probs, dim=1).item())

            self.model.zero_grad()
            logits[0, 1].backward()

            activations = captured_act[0]
            gradients = captured_grad[0]
        finally:
            h_fwd.remove()
            h_bwd.remove()

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1)).squeeze(0).cpu().numpy()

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
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

        # Alpha-blend proportional to activation intensity so inactive regions keep original colors
        alpha = np.clip(cam_resized, 0.0, 1.0)[:, :, None] * 0.55
        if pred_class == 0 and prob_parasitized < 0.25:
            alpha *= 0.2
        overlay = np.clip(rgb.astype(np.float32) * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255)
        return pred_class, prob_parasitized, overlay.astype(np.uint8)
