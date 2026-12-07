"""ACE-Step 1.5 on Apple Silicon (MLX for the DiT, PyTorch MPS for the rest), for `music_gen.py --cloud local`.

Runs inside ACE-Step's own environment, not a PEP 723 one: upstream pins torch,
transformers 4.57 and its own code, so `uv run tools/local_gpu.py install music_gen`
clones ACE-Step-1.5 at the tag the Modal app uses into ~/.video-toolkit/ and
syncs its lockfile. Same request and response as docker/modal-music-gen/app.py.

    ~/.video-toolkit/acestep-1.5/.venv/bin/python tools/local/music_gen_worker.py request.json result.json
"""
import base64
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ACESTEP_DIR = Path(os.environ.get("LOCAL_ACESTEP_DIR", Path.home() / ".video-toolkit" / "acestep-1.5"))
# The 2B turbo DiT (RunPod's model), in the main download. The Modal app's XL turbo
# (LOCAL_MUSIC_GEN_MODEL=acestep-v15-xl-turbo) loads at fp32 on a Mac and keeps a
# PyTorch copy beside the MLX one, about 40 GB: on a 48 GB M5 Pro it swapped, 7.9 s
# a step against 0.09 s for the 2B (2026-12-03, docs/local-gpu.md).
DIT_CONFIG = os.environ.get("LOCAL_MUSIC_GEN_MODEL", "acestep-v15-turbo")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def write_b64(b64: str, name: str, work: str) -> str:
    """Decode an input clip and hand ACE-Step a WAV: it reads WAV with soundfile, but
    anything else through torchcodec, which loads only FFmpeg 4-8 (Homebrew is on 9)."""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = Path(work) / f"{name}.in"
    raw.write_bytes(base64.b64decode(b64))
    wav = Path(work) / f"{name}.wav"
    ffmpeg("-i", str(raw), str(wav))
    return str(wav)


def run(req: dict, work: str) -> dict:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(ACESTEP_DIR))
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    log(f"Loading ACE-Step 1.5 ({DIT_CONFIG}); the first run downloads the weights...")
    t0 = time.time()
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(ACESTEP_DIR), config_path=DIT_CONFIG, device="auto",
        prefer_source="huggingface", use_mlx_dit=True,
    )
    if not ok:
        return {"error": f"ACE-Step init failed: {status}"}
    log(status.strip())
    log(f"Loaded in {time.time() - t0:.1f}s")

    task_type = req.get("task_type", "text2music")
    seed = req.get("seed")
    seed = random.randint(0, 2**32 - 1) if seed is None else int(seed)
    steps = int(req.get("inference_steps", 8))
    shift = float(req.get("shift", 3.0))  # the turbo schedule; see the Modal app
    audio_format = req.get("audio_format", "mp3")

    params = GenerationParams(
        task_type=task_type,
        caption=req.get("prompt", ""),
        lyrics=req.get("lyrics", ""),
        duration=float(req.get("audio_duration", 30)),
        inference_steps=steps,
        shift=shift,
        seed=seed,
        vocal_language=req.get("vocal_language", "unknown"),
    )
    if req.get("bpm"):
        params.bpm = int(req["bpm"])
    if req.get("key_scale"):
        params.keyscale = req["key_scale"]
    if req.get("time_signature"):
        params.timesignature = str(req["time_signature"])
    if task_type == "cover":
        if not req.get("reference_audio_base64"):
            return {"error": "reference_audio_base64 required for cover task"}
        # v0.1.8 covers src_audio (the track being reworked); reference_audio alone fails with
        # "Task 'cover' requires source audio". The track is both the source and the style.
        params.src_audio = params.reference_audio = write_b64(req["reference_audio_base64"], "reference", work)
        params.audio_cover_strength = float(req.get("audio_cover_strength", 0.7))
    elif task_type == "extract":
        if not req.get("src_audio_base64"):
            return {"error": "src_audio_base64 required for extract task"}
        params.src_audio = write_b64(req["src_audio_base64"], "source", work)

    # wav32 is the one format ACE-Step writes with soundfile alone; ffmpeg makes the requested one below.
    config = GenerationConfig(batch_size=1, audio_format="wav32", seeds=[seed], use_random_seed=False)
    log(f"Generating: {task_type}, {params.duration}s, {steps} steps, shift={shift}, seed={seed}")
    start = time.time()
    result = generate_music(dit_handler=handler, llm_handler=None, params=params, config=config,
                            save_dir=str(Path(work) / "out"))
    inference_ms = int((time.time() - start) * 1000)
    if not result or not result.success or not result.audios:
        return {"error": str(result.error if result and result.error else "No audio generated")}

    entry = result.audios[0]
    raw_path = entry.get("path", "")
    if not raw_path or not Path(raw_path).exists():
        return {"error": "No output audio file produced"}
    out_path = str(Path(work) / f"music.{audio_format}")
    codec = {"mp3": ["-codec:a", "libmp3lame", "-b:a", "192k"], "wav": ["-codec:a", "pcm_s16le"]}
    ffmpeg("-i", raw_path, *codec.get(audio_format, []), out_path)
    ap = entry.get("params", {})
    response = {
        "success": True,
        "seed_value": ap.get("seed", seed),
        "metas": {
            "bpm": ap.get("bpm"),
            "keyscale": ap.get("keyscale", ap.get("key_scale")),
            "duration": ap.get("duration"),
            "timesignature": ap.get("timesignature"),
        },
        "inference_time_ms": inference_ms,
        "model": f"ACE-Step 1.5 {DIT_CONFIG} (local)",
        "audio_base64": base64.b64encode(Path(out_path).read_bytes()).decode("ascii"),
    }
    try:
        import soundfile as sf
        response["actual_duration_seconds"] = round(sf.info(out_path).duration, 2)
    except Exception:
        pass
    return response


def main():
    req_path, res_path = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        with tempfile.TemporaryDirectory(prefix="acestep_local_") as work:
            result = run(json.loads(req_path.read_text()), work)
    except Exception as e:  # report, don't crash: the caller reads the result file
        log(traceback.format_exc())
        result = {"error": f"{type(e).__name__}: {e}"}
    res_path.write_text(json.dumps(result))
    sys.exit(1 if result.get("error") else 0)


if __name__ == "__main__":
    main()
