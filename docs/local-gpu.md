# Running the GPU tools on this Mac (`--cloud local`)

Voiceover, images and music can run on an Apple Silicon Mac instead of a cloud GPU. Pass `--cloud local`, or put
`TOOLKIT_GPU=local` in `.env` to make it the default for the three tools that support it. There is no account
and no bill; the first call to each model downloads its weights.

| Tool | Model on the Mac | Same as the cloud? | Weights |
|------|------------------|--------------------|---------|
| `qwen3_tts.py`, `voiceover.py --provider qwen3` | Qwen3-TTS 1.7B (MLX bf16, mlx-audio) | Yes, all three modes | 4.3 GB a mode |
| `flux2.py` | FLUX.2 klein 4B (mflux), generate and edit | Yes (the Apache-2.0 4B) | about 15 GB |
| `music_gen.py` | ACE-Step 1.5 2B Turbo (MLX DiT) | RunPod's model; Modal runs XL Turbo | about 10 GB |

Everything else that needs a GPU (image editing with Qwen-Edit, upscaling, talking heads, watermark removal, LTX-2
clips) still needs Modal or RunPod. Those tools keep their cloud default even with `TOOLKIT_GPU=local`.

## Setup

```bash
uv run tools/local_gpu.py doctor               # what this Mac can run locally
uv run tools/local_gpu.py install music_gen    # once, for music only (clone and sync ACE-Step 1.5)
echo "TOOLKIT_GPU=local" >> .env               # optional: make local the default
```

Voice and images need nothing installed. Each has a worker in `tools/local/` that declares its own dependencies
inline (PEP 723), so `uv run` builds it an isolated, cached environment on the first call (about 0.5 GB for voice,
1.1 GB for images). They can't live in the project environment: mflux needs Pillow 12 or later and moviepy caps it
below 12.

Music is the exception. ACE-Step pins its own torch and transformers 4.57 and runs its own code, so `install`
clones ACE-Step-1.5 at v0.1.8 (the tag and commit the Modal app pins) into `~/.video-toolkit/acestep-1.5` and
syncs its lockfile there (1.3 GB). `LOCAL_ACESTEP_DIR` moves it.

Weights go to the Hugging Face cache (`~/.cache/huggingface/hub`), except ACE-Step's, which go to
`~/.video-toolkit/acestep-1.5/checkpoints`. All of it is public: no Hugging Face token is needed.

## What it took on an M5 Pro (48 GB), 2026-12-03

| Job | First call | After that |
|-----|------------|------------|
| A 5.9 s line, built-in voice (Ryan, warm) | 78 s, 64 s of it the download | 4 s |
| A 4.8 s line, cloned voice | 61 s, mostly the download | 4.3 s |
| A 1024x1024 image | 247 s, 224 s of it the download | 14 s of inference |
| A 1280x720 image | | 15 s |
| An edit of a 1024x1024 image | | 25 s |
| 30 s of music | | 17.5 s |
| A 15 s cover of a 30 s track | | 19 s |

A cached call is close to a warm Modal call, and there is no cold start. Every call loads its model afresh (1 to 6 s
once cached); nothing stays resident between calls.

Whisper read back every word of the voice tests, and the music came out at normal levels (around -14 to -16 LUFS
before `qc.py --fix`).

## How it works

`cloud_gpu.call_cloud_endpoint(provider="local")` hands the request to `tools/local_gpu.py`, which writes it to a
file, runs the tool's worker on it and reads back the result. A worker takes the same request as the tool's Modal
app and returns the same response (audio or image as base64), so each tool's download, pacing and QC code runs
unchanged. Inputs stay on the machine: a cloned voice's reference is passed as a path, and the R2 settings are
dropped from the request. The spend log records local calls at $0.

To add another tool: write `tools/local/<tool>_worker.py` with the Modal app's request and response, add it to
`LOCAL_WORKERS` in `local_gpu.py`, and add `local` to the tool's `--cloud` choices with `default_provider()` as
the default.

## Differences from the cloud

- **Music uses the 2B Turbo model.** The Modal app's XL Turbo works (`LOCAL_MUSIC_GEN_MODEL=acestep-v15-xl-turbo`)
  but loads at fp32 on a Mac and keeps a PyTorch copy beside the MLX one, about 40 GB. On the 48 GB M5 Pro it
  swapped: 7.9 s a step against 0.09 s for the 2B, so 15 s of music took 2 minutes. Try it only with 64 GB or more.
  Its weights are another 19 GB in `checkpoints/acestep-v15-xl-turbo`.
- **A cover keeps the length of the track it covers.** ACE-Step v0.1.8 covers `src_audio` and takes the length
  from it, so `--duration` doesn't shorten it.
- **ACE-Step writes 32-bit WAV and ffmpeg makes the MP3.** torchaudio 2.10 saves and loads through torchcodec,
  which loads only FFmpeg 4 to 8; Homebrew's is 9. The worker hands ACE-Step WAV inputs for the same reason.
- **Images:** `LOCAL_FLUX2_QUANTIZE=8` (or 4) quantizes the model on load for less memory, at some quality.
- **Voice:** `LOCAL_QWEN3_TTS_CUSTOM_VOICE_MODEL` (and `_CLONE_`, `_VOICE_DESIGN_`) swap in another MLX build, such
  as a 0.6B or 8-bit one.

## Not supported

- Macs with Intel chips, Linux and Windows: MLX is Apple Silicon only. `--cloud local` says so and stops; use
  Modal or RunPod.
- `video_job.py` doesn't know about `local` yet: its checks before a job look for a Modal or RunPod endpoint.

## Removing it

```bash
rm -rf ~/.video-toolkit/acestep-1.5
rm -rf ~/.cache/huggingface/hub/models--mlx-community--Qwen3-TTS-* ~/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B
uv cache clean   # the workers' environments, among everything else uv has cached
```
