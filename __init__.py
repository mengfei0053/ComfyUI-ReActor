import os
import sys
import shutil
import urllib.request
import zipfile

# Make repository modules importable (r_facelib, scripts, ...).
repo_dir = os.path.dirname(os.path.realpath(__file__))
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

# Gateway-local bootstrap: install.py is not executed by comfy-colab-kit, so fetch
# the ReActor weights that live outside the standard model directories here.
_COMFY_ROOT = os.path.dirname(os.path.dirname(repo_dir))
_MODELS = os.path.join(_COMFY_ROOT, "models")


def _download(url, dest):
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        print(f"[ReActor-GW] downloading {os.path.basename(dest)} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 4 << 20)
        os.replace(tmp, dest)
        return True
    except Exception as e:
        print(f"[ReActor-GW] download failed {os.path.basename(dest)}: {e}", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


_download(
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    os.path.join(_MODELS, "insightface", "inswapper_128.onnx"),
)
_download(
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.pth",
    os.path.join(_MODELS, "facerestore_models", "GFPGANv1.4.pth"),
)


from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
