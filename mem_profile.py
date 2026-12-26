"""
Read-only: how much RAM each part of the search server takes, and how fast one query is. Changes nothing.
Each case runs in its own process, so the numbers don't mix.
    python mem_profile.py
"""
import json
import subprocess
import sys

CASES = ["rr_direct", "rr_lazy", "rr_lazy_cpufree"]
Q = ["rules for the robot battle at the STEM olympiad", "unity script that tears storm clouds into pieces",
     "регламент битвы роботов", "my chess tournament certificate"]


def child(case):
    import os
    import time
    import psutil
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    proc = psutil.Process()
    mem = lambda: proc.memory_info().private / 2**30        # noqa: E731
    out = {"case": case}
    t = time.time()
    import numpy as np
    from pom import vectors
    out["start_gb"] = round(mem(), 2)
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from pom import config as C
    from pom.rerank import RERANK_MODEL

    def embed(model, tok, dev, texts):
        with torch.no_grad():
            enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            v = model(**enc).last_hidden_state[:, 0].float()
            return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()

    if case == "cuda_init" or case == "cuda_lazy":
        torch.zeros(1, device="cuda")
        out["lazy"] = os.environ.get("CUDA_MODULE_LOADING")
    if case == "tokenizer":
        tok = AutoTokenizer.from_pretrained(C.EMBED_MODEL)
        out["tok_type"] = type(tok).__name__
    if case.startswith("emb") or case == "both_direct":
        tok = AutoTokenizer.from_pretrained(C.EMBED_MODEL)
        dtype = torch.bfloat16 if case in ("emb_bf16", "both_direct") else torch.float32
        m = AutoModel.from_pretrained(C.EMBED_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True).eval()
        embed(m, tok, "cpu", Q[:1])
        t1 = time.time()
        v = embed(m, tok, "cpu", Q)
        out["query_s"] = round((time.time() - t1) / len(Q), 3)
        out["emb_gb"] = round(mem(), 2)
        if case == "emb_bf16":
            ref = AutoModel.from_pretrained(C.EMBED_MODEL, low_cpu_mem_usage=True).eval()
            r = embed(ref, tok, "cpu", Q)
            out["cos_to_fp32"] = [round(float(x), 5) for x in (v * r).sum(1)]
            del ref
    if case.startswith("rr") or case == "both_direct":
        out["lazy"] = os.environ.get("CUDA_MODULE_LOADING")
        rtok = AutoTokenizer.from_pretrained(RERANK_MODEL)
        rm = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, low_cpu_mem_usage=True,
                                                                device_map="cuda").eval()
        out["after_load_gb"] = round(mem(), 2)
        if case == "rr_lazy_cpufree":
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            out["after_gc_gb"] = round(mem(), 2)
        with torch.no_grad():
            enc = rtok([Q[0]] * 2, ["The battle of robots rules", "a cake recipe"], padding=True,
                       return_tensors="pt").to("cuda")
            out["scores"] = [round(x, 3) for x in torch.sigmoid(rm(**enc).logits.view(-1).float()).tolist()]
        out["after_forward_gb"] = round(mem(), 2)
        out["vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        out["rss_gb"] = round(proc.memory_info().rss / 2**30, 2)
    out["load_s"] = round(time.time() - t, 1)
    out["private_gb"] = round(mem(), 2)
    print(json.dumps(out, ensure_ascii=False))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    import os
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")   # models are on disk: no network
    for c in CASES:
        e = dict(env, CUDA_MODULE_LOADING="LAZY") if "lazy" in c else dict(env, CUDA_MODULE_LOADING="EAGER")
        r = subprocess.run([sys.executable, __file__, "--child", c], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600, env=e)
        line = (r.stdout.strip().splitlines() or ["?"])[-1]
        print(line if r.returncode == 0 else f'{{"case": "{c}", "error": {json.dumps(r.stderr[-300:])}}}', flush=True)


if __name__ == "__main__":
    main()
