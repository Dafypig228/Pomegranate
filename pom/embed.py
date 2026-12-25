"""bge-m3 text embedder (fp32 on the GTX 1650: fp16 is 4x slower on this card)."""

import os

from . import config as C

os.environ.setdefault("HF_HOME", str(C.HOME / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Embedder:
    def __init__(self, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(C.EMBED_MODEL)
        self.model = AutoModel.from_pretrained(C.EMBED_MODEL).to(self.device).eval()

    def __call__(self, texts):
        """Returns a float32 numpy array (n, 1024), rows normalized."""
        torch = self.torch
        import numpy as np
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), C.EMBED_BATCH):
                enc = self.tok(texts[i:i + C.EMBED_BATCH], padding=True, truncation=True,
                               max_length=C.EMBED_MAX_TOKENS, return_tensors="pt").to(self.device)
                v = self.model(**enc).last_hidden_state[:, 0]          # bge-m3: CLS token
                out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024), "float32")
