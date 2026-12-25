"""Cross-encoder reranker: reads (question, file text) pairs together and scores how well they match.
Default model: BAAI/bge-reranker-v2-m3 (multilingual: en/ru/kk). Score = sigmoid(logit), 0..1."""

import os
import time

from . import config as C

os.environ.setdefault("HF_HOME", str(C.HOME / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

RERANK_MODEL = getattr(C, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3")


class Reranker:
    def __init__(self, device=None, model=None, max_tokens=160):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        name = model or RERANK_MODEL
        extra = {"trust_remote_code": True} if "jina" in name.lower() else {}
        self.tok = AutoTokenizer.from_pretrained(name, **extra)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, **extra).to(self.device).eval()
        self.name = name
        self.max_tokens = max_tokens
        self.last_time = 0.0

    def __call__(self, query, docs, batch=16):
        torch = self.torch
        t = time.time()
        out = []
        with torch.no_grad():
            for i in range(0, len(docs), batch):
                enc = self.tok([query] * len(docs[i:i + batch]), docs[i:i + batch], padding=True, truncation="only_second",
                               max_length=self.max_tokens, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                out += torch.sigmoid(logits).cpu().tolist()
        self.last_time = time.time() - t
        return out
