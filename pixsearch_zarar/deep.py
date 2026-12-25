"""Deep image embeddings with EfficientNet-B0.

Author: Muhammad Zarar

EfficientNet-B0 pretrained on ImageNet is used as a frozen feature
extractor: the classification head is removed and the 1280-dimensional
pooled feature is L2-normalised. The same backbone family powers my
RetinaScan diabetic-retinopathy project, so this project deliberately
reuses a model I already understand well.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .features import l2_normalise


class DeepExtractor:
    name = "deep_efficientnet_b0"
    dim = 1280

    def __init__(self, device: str | None = None) -> None:
        import torch
        from torchvision import transforms
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        model.classifier = torch.nn.Identity()
        self.model = model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract_pil(self, image: Image.Image) -> np.ndarray:
        return self.extract_batch([image])[0]

    def extract_path(self, path: str) -> np.ndarray:
        with Image.open(path) as image:
            return self.extract_pil(image.convert("RGB"))

    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        batch = torch.stack([self.transform(im.convert("RGB")) for im in images])
        with torch.no_grad():
            features = self.model(batch.to(self.device)).cpu().numpy()
        return np.stack([l2_normalise(row) for row in features]).astype(np.float32)
