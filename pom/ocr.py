"""RapidOCR (PaddleOCR PP-OCRv5 'cyrillic': Kazakh + Russian + English) on the GPU."""


def _cuda_dlls():
    """onnxruntime-gpu needs cuBLAS/cuDNN DLLs of its own CUDA major version. torch (cu126) ships the
    CUDA 12 ones in torch\\lib: make them findable, so an onnxruntime update doesn't drop OCR to a crash."""
    import os
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.submodule_search_locations:
            lib = os.path.join(list(spec.submodule_search_locations)[0], "lib")
            if os.path.isdir(lib):
                os.add_dll_directory(lib)
                os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def make_engine():
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    params = {"Rec.lang_type": LangRec.CYRILLIC, "Rec.ocr_version": OCRVersion.PPOCRV5,
              "Det.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
              "Det.model_type": ModelType.MOBILE, "Global.log_level": "error"}
    device = "cpu"
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            _cuda_dlls()
            try:
                ort.preload_dlls()        # CUDA + cuDNN from the nvidia-* pip packages, when present
            except Exception:
                pass
            params["EngineConfig.onnxruntime.use_cuda"] = True
            device = "gpu"
    except ImportError:
        pass
    eng = RapidOCR(params=params)

    def run(img):
        """img: HxWx3 uint8 array. Returns (text, boxes as fractions of the image)."""
        r = eng(img)
        h, w = img.shape[:2]
        boxes = []
        for b in (r.boxes if r.boxes is not None else []):
            xs, ys = [p[0] for p in b], [p[1] for p in b]
            boxes.append([round(float(min(xs)) / w, 4), round(float(min(ys)) / h, 4),
                          round(float(max(xs)) / w, 4), round(float(max(ys)) / h, 4)])
        return "\n".join(r.txts or []), boxes
    return device, run
