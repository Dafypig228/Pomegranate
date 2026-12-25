"""SigLIP 2 picture/text encoder for image search (fp32: fp16 is 4x slower on the GTX 1650)."""

import os

from . import config as C

os.environ.setdefault("HF_HOME", str(C.HOME / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL = "google/siglip2-base-patch16-224"      # measured: ~43 pictures/s on this laptop
DIM = 768
BATCH = 32


class Siglip:
    def __init__(self, device=None):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(self.device).eval()

    def _norm(self, v):
        import numpy as np
        if not isinstance(v, self.torch.Tensor):          # newer transformers return an output object
            v = getattr(v, "pooler_output", None) if getattr(v, "pooler_output", None) is not None else v[0]
        v = self.torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()
        return v.astype(np.float32)

    def images(self, pil_images):
        """(n, 768) normalized vectors for a list of PIL RGB images."""
        import numpy as np
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pil_images), BATCH):
                inp = self.proc(images=pil_images[i:i + BATCH], return_tensors="pt")
                pv = inp["pixel_values"].to(self.device)
                out.append(self._norm(self.model.get_image_features(pixel_values=pv)))
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)

    def texts(self, texts):
        """(n, 768) normalized vectors for search queries (any language)."""
        with self.torch.no_grad():
            texts = [t.lower() for t in texts]                # SigLIP 2 was trained on lowercase text
            inp = self.proc(text=texts, padding="max_length", max_length=64, truncation=True,
                            return_tensors="pt").to(self.device)
            return self._norm(self.model.get_text_features(**inp))
