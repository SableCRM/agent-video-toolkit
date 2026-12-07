# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mflux==0.24.0"]
# ///
"""FLUX.2 klein 4B on Apple Silicon (mflux, MLX), for `flux2.py --cloud local`.

Same request and response as docker/modal-flux2/app.py and the same model
(black-forest-labs/FLUX.2-klein-4B, Apache-2.0), so generate and edit both work.

    uv run tools/local/flux2_worker.py request.json result.json
"""
import base64
import io
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MAX_EDIT_PIXELS = 1024 * 1024


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def edit_size(width: int, height: int) -> tuple[int, int]:
    """The output size for an edit: the first image's, at most ~1 MP, in multiples of 16 (as diffusers does)."""
    scale = min(1.0, math.sqrt(MAX_EDIT_PIXELS / (width * height)))
    return max(16, int(width * scale) // 16 * 16), max(16, int(height * scale) // 16 * 16)


def run(req: dict) -> dict:
    from PIL import Image

    prompt = req.get("prompt")
    if not prompt:
        return {"error": "Missing required 'prompt' in input"}
    operation = req.get("operation", "generate")
    seed = req.get("seed")
    seed = random.randint(0, 2**32 - 1) if seed is None else int(seed)
    steps = int(req.get("num_inference_steps", 4))
    guidance = float(req.get("guidance_scale", 1.0))
    quantize = int(os.environ["LOCAL_FLUX2_QUANTIZE"]) if os.environ.get("LOCAL_FLUX2_QUANTIZE") else None

    with tempfile.TemporaryDirectory(prefix="flux2_local_") as work:
        if operation == "edit":
            from mflux.models.flux2.variants import Flux2KleinEdit

            sources = [req.get("image_base64")] + list(req.get("images_base64") or [])[:2]
            if not sources[0]:
                return {"error": "Missing required 'image_base64' for edit operation"}
            paths = []
            for i, b64 in enumerate(sources):
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                p = Path(work) / f"input_{i}.png"
                Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").save(p)
                paths.append(str(p))
            with Image.open(paths[0]) as first:
                width, height = edit_size(*first.size)
            log(f"Loading {MODEL_ID} (edit, {len(paths)} image{'s' if len(paths) > 1 else ''})...")
            model = Flux2KleinEdit(quantize=quantize)
            start = time.time()
            image = model.generate_image(seed=seed, prompt=prompt, num_inference_steps=steps,
                                         width=width, height=height, guidance=guidance, image_paths=paths)
        else:
            from mflux.models.flux2.variants import Flux2Klein

            width, height = int(req.get("width", 1024)), int(req.get("height", 1024))
            log(f"Loading {MODEL_ID}...")
            model = Flux2Klein(quantize=quantize)
            start = time.time()
            image = model.generate_image(seed=seed, prompt=prompt, num_inference_steps=steps,
                                         width=width, height=height, guidance=guidance)

        out = image.image
        buf = io.BytesIO()
        out.save(buf, format="PNG")

    return {
        "success": True,
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "seed": seed,
        "inference_time_ms": int((time.time() - start) * 1000),
        "image_size": list(out.size),
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "model": MODEL_ID + (f" (MLX, {quantize}-bit)" if quantize else " (MLX)"),
    }


def main():
    req_path, res_path = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        result = run(json.loads(req_path.read_text()))
    except Exception as e:  # report, don't crash: the caller reads the result file
        log(traceback.format_exc())
        result = {"error": f"{type(e).__name__}: {e}"}
    res_path.write_text(json.dumps(result))
    sys.exit(1 if result.get("error") else 0)


if __name__ == "__main__":
    main()
