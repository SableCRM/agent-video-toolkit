# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-audio==0.6.9", "soundfile>=0.12"]
# ///
"""Qwen3-TTS on Apple Silicon (MLX), for `qwen3_tts.py --cloud local`.

Same request and response as docker/modal-qwen3-tts/app.py, with the same 1.7B
models (MLX bf16 conversions), except that clone mode reads `ref_audio_path`
from disk instead of downloading `ref_audio_url`.

    uv run tools/local/qwen3_tts_worker.py request.json result.json
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # a harmless model-type notice on every load

MODELS = {
    "custom_voice": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
    "clone": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "voice_design": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def as_list(value, length):
    if isinstance(value, list):
        if len(value) != length:
            raise ValueError(f"list length mismatch: got {len(value)}, need {length}")
        return value
    return [value] * length


def joined(results):
    """One waveform from everything a generate call yields (it splits long text into segments)."""
    import numpy as np
    parts = [np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in results]
    if not parts:
        raise RuntimeError("the model returned no audio")
    return np.concatenate(parts)


def run(req: dict) -> dict:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    text_in = req.get("text")
    if not text_in:
        return {"error": "Missing required field: text"}
    is_batch = isinstance(text_in, list)
    texts = text_in if is_batch else [text_in]
    if any(not t for t in texts):
        return {"error": "text list must contain non-empty strings"}

    mode = req.get("mode", "custom_voice")
    if mode not in MODELS:
        return {"error": f"unknown mode: {mode}"}
    output_format = req.get("output_format", "mp3")
    languages = [str(lang).lower() for lang in as_list(req.get("language", "Auto"), len(texts))]
    sampling = {k: float(req[k]) for k in ("temperature", "top_p") if k in req}

    repo = os.environ.get(f"LOCAL_QWEN3_TTS_{mode.upper()}_MODEL", MODELS[mode])
    log(f"Loading {repo}...")
    t0 = time.time()
    model = load_model(repo)
    log(f"Loaded in {time.time() - t0:.1f}s")
    sr = model.sample_rate

    wavs = []
    if mode == "clone":
        ref_path = req.get("ref_audio_path")
        ref_text = req.get("ref_text")
        if not ref_path or not Path(ref_path).exists():
            return {"error": f"ref_audio_path not found: {ref_path}"}
        if not ref_text:
            return {"error": "ref_text is required for clone mode"}
        # The model caches the encoded reference by content, so every text shares one prompt.
        for i, (t, lang) in enumerate(zip(texts, languages)):
            wavs.append(joined(model.generate(text=t, ref_audio=ref_path, ref_text=ref_text,
                                              lang_code=lang, **sampling)))
            log(f"  [{i + 1}/{len(texts)}] generated")
    elif mode == "voice_design":
        if is_batch:
            return {"error": "voice_design mode expects a single seed text, not a list"}
        instruct = req.get("instruct")
        if not instruct:
            return {"error": "voice_design mode requires 'instruct'"}
        wavs.append(joined(model.generate_voice_design(text=texts[0], instruct=instruct,
                                                       language=languages[0], **sampling)))
    else:
        speaker = req.get("speaker", "Ryan")
        instruct = req.get("instruct") or None
        for i, (t, lang) in enumerate(zip(texts, languages)):
            wavs.append(joined(model.generate_custom_voice(text=t, speaker=speaker, language=lang,
                                                           instruct=instruct, **sampling)))
            log(f"  [{i + 1}/{len(texts)}] generated")

    outputs = []
    with tempfile.TemporaryDirectory(prefix="qwen3tts_local_") as work:
        for i, wav in enumerate(wavs):
            wav_path = Path(work) / f"output_{i}.wav"
            sf.write(str(wav_path), wav, sr)
            out_path = wav_path
            if output_format == "mp3":
                out_path = wav_path.with_suffix(".mp3")
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
                                "-codec:a", "libmp3lame", "-b:a", "192k", str(out_path)], check=True)
            outputs.append({
                "duration_seconds": round(len(wav) / sr, 2),
                "audio_base64": base64.b64encode(out_path.read_bytes()).decode("ascii"),
            })

    result = {"success": True, "mode": mode, "model": repo, "outputs": outputs}
    if not is_batch:
        result.update({k: outputs[0][k] for k in ("audio_base64", "duration_seconds")})
    return result


def main():
    req_path, res_path = Path(sys.argv[1]), Path(sys.argv[2])
    start = time.time()
    try:
        result = run(json.loads(req_path.read_text()))
    except Exception as e:  # report, don't crash: the caller reads the result file
        log(traceback.format_exc())
        result = {"error": f"{type(e).__name__}: {e}"}
    result["processing_time_seconds"] = round(time.time() - start, 2)
    res_path.write_text(json.dumps(result))
    sys.exit(1 if result.get("error") else 0)


if __name__ == "__main__":
    main()
