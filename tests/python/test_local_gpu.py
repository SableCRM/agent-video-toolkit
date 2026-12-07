"""--cloud local: which tools default to it, and the worker protocol (no MLX needed)."""
import base64
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import cloud_gpu  # noqa: E402
import local_gpu  # noqa: E402
import music_gen  # noqa: E402


class DefaultProviderTest(unittest.TestCase):
    def provider(self, tool, value=None, fallback="modal"):
        env = {} if value is None else {"TOOLKIT_GPU": value}
        with mock.patch.dict(os.environ, env, clear=False):
            if value is None:
                os.environ.pop("TOOLKIT_GPU", None)
            return local_gpu.default_provider(tool, fallback)

    def test_without_the_setting_tools_keep_their_cloud_default(self):
        self.assertEqual(self.provider("qwen3_tts"), "modal")

    def test_local_is_the_default_for_every_tool_with_a_worker(self):
        for tool in ("qwen3_tts", "flux2", "music_gen"):
            self.assertEqual(self.provider(tool, "local"), "local", tool)

    def test_a_tool_without_a_worker_keeps_its_cloud(self):
        self.assertEqual(self.provider("upscale", "local"), "modal")

    def test_the_setting_can_name_a_cloud_too(self):
        self.assertEqual(self.provider("flux2", "RunPod"), "runpod")

    def test_music_picks_local_before_an_endpoint_that_is_set_up(self):
        env = {"TOOLKIT_GPU": "local", "MODAL_MUSIC_GEN_ENDPOINT_URL": "https://x"}
        self.assertEqual(music_gen.default_cloud(env), "local")


FAKE_WORKER = textwrap.dedent("""
    import json, sys
    req = json.load(open(sys.argv[1]))
    json.dump({"success": True, "echo": req}, open(sys.argv[2], "w"))
""")


class CallLocalTest(unittest.TestCase):
    """call_local runs a worker on a request file and reads its result file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.worker = Path(self.tmp.name) / "worker.py"
        self.worker.write_text(FAKE_WORKER)
        patches = [
            mock.patch.object(local_gpu, "machine_ok", return_value=None),
            mock.patch.object(local_gpu, "worker_command",
                              return_value=([sys.executable, str(self.worker)], None)),
            mock.patch.dict(os.environ, {"MEDIA_SPEND_LOG": str(Path(self.tmp.name) / "spend.log")}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_the_worker_gets_the_request_without_r2_credentials(self):
        result, _ = local_gpu.call_local({"input": {"text": "hi", "r2": {"secret": "x"}}}, "qwen3_tts")
        self.assertEqual(result["echo"], {"text": "hi"})

    def test_a_worker_that_writes_no_result_is_an_error(self):
        self.worker.write_text("import sys; sys.exit(3)")
        result, _ = local_gpu.call_local({"input": {}}, "flux2")
        self.assertIn("exited 3", result["error"])

    def test_a_tool_without_a_worker_is_refused(self):
        result, elapsed = local_gpu.call_local({"input": {}}, "upscale")
        self.assertIn("no local worker", result["error"])
        self.assertEqual(elapsed, 0)

    def test_cloud_gpu_routes_local_and_records_it_as_free(self):
        result, _ = cloud_gpu.call_cloud_endpoint("local", {"input": {"prompt": "p"}}, "flux2", verbose=False)
        self.assertEqual(result["echo"], {"prompt": "p"})
        receipt = json.loads((Path(self.tmp.name) / "spend.log").read_text().splitlines()[-1])
        self.assertEqual((receipt["provider"], receipt["cost_usd"]), ("local", 0.0))


class MachineTest(unittest.TestCase):
    def test_anything_but_apple_silicon_is_told_to_use_a_cloud(self):
        with mock.patch.object(local_gpu.sys, "platform", "linux"):
            self.assertIn("Apple Silicon", local_gpu.machine_ok())


def silent_wav(seconds=1.0, rate=24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return buf.getvalue()


class CloneReadsInPlaceTest(unittest.TestCase):
    """A local clone sends the reference as a path: nothing is uploaded."""

    def test_the_reference_goes_as_a_path_not_an_upload(self):
        import qwen3_tts

        captured = {}

        def fake_call(provider, payload, **kw):
            captured.update(payload["input"])
            return {"outputs": [{"audio_base64": base64.b64encode(silent_wav()).decode()}]}, 1.0

        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(silent_wav())
            with mock.patch("cloud_gpu.call_cloud_endpoint", side_effect=fake_call), \
                 mock.patch.object(qwen3_tts, "upload_to_storage") as upload:
                result = qwen3_tts.generate_audio("Hello there.", str(Path(tmp) / "out.wav"), ref_audio=str(ref),
                                                  ref_text="Reference.", output_format="wav", cloud="local",
                                                  verbose=False)
            upload.assert_not_called()
        self.assertTrue(result["success"], result)
        self.assertEqual(captured["ref_audio_path"], str(ref.resolve()))
        self.assertNotIn("ref_audio_url", captured)
        self.assertNotIn("r2", captured)


if __name__ == "__main__":
    unittest.main()
