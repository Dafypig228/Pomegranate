"""Print versions of the libraries Pomegranate uses (quick check after installs)."""
import importlib
import sys

print("python", sys.version.split()[0])
for name in ["fastmcp", "torch", "transformers", "PIL", "pillow_heif", "rawpy", "pymupdf", "numpy", "psutil",
             "onnxruntime", "rapidocr", "cv2", "av", "decord"]:
    try:
        m = importlib.import_module(name)
        print(f"{name:14} {getattr(m, '__version__', getattr(m, 'VERSION', '?'))}")
    except Exception as e:
        print(f"{name:14} -- {type(e).__name__}")
try:
    import torch
    print("cuda", torch.cuda.is_available(), torch.version.cuda)
except Exception:
    pass
for path in ["fastmcp.utilities.types:Image", "fastmcp:Image", "mcp.types:ImageContent"]:
    mod, attr = path.split(":")
    try:
        print(path, hasattr(importlib.import_module(mod), attr))
    except Exception as e:
        print(path, type(e).__name__)
import shutil
for exe in ["ffmpeg", "ffprobe"]:
    print(exe, shutil.which(exe))
