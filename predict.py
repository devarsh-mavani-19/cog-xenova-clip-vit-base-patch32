"""
CLIP ViT-B/32 image embedding extractor for Replicate.

Accepts a single image and returns its 512-dimensional CLIP embedding
as a JSON list of floats. This matches the embedding space produced by
Xenova/clip-vit-base-patch32, so vectors are directly comparable.
"""

import io
import base64
from typing import Any, List

import torch
from PIL import Image
from cog import BasePredictor, Input, Path
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"


class Predictor(BasePredictor):
    def setup(self):
        """Load CLIP ViT-B/32 into GPU memory once at startup."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_ID)

    def predict(
        self,
        image: Path = Input(description="Image to compute CLIP embedding for"),
    ) -> List[float]:
        """
        Compute the 512-dimensional CLIP image embedding.

        Returns a JSON array of 512 floats (L2-normalised).
        """
        img = Image.open(str(image)).convert("RGB")

        inputs = self.processor(images=img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            embedding = self.model.get_image_features(**inputs)

        # L2-normalise so cosine similarity = dot product
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.squeeze().cpu().tolist()
