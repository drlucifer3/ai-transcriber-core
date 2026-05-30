import importlib
import os
import sys
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient


class TestAPIHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["OPENAI_API_KEY"] = "test-key"
        os.environ["GOOGLE_API_KEY"] = "test-google-key"
        os.environ["APP_API_TOKEN"] = "test-token"
        os.environ["JOB_TTL_SECONDS"] = "1"
        os.environ["RATE_LIMIT_REQUESTS"] = "2"
        os.environ["RATE_LIMIT_WINDOW_SECONDS"] = "60"

        if "main" in sys.modules:
            del sys.modules["main"]

        cls.main = importlib.import_module("main")
        cls.main.ai_service.generate_response = lambda text, prompt, model="gpt-4o": "ok"
        cls.main.ai_service.generate_student_guide = lambda text, model="gpt-4o": "guide"
        cls.client = TestClient(cls.main.app, headers={"X-API-Token": "test-token"})

    def setUp(self):
        self.main.jobs.clear()
        self.main.rate_limit_store.clear()

    def test_upload_rejects_unsupported_formats(self):
        response = self.client.post(
            "/upload",
            data={"transcription_mode": "local"},
            files={"file": ("audio.txt", b"not-an-mp4", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Formato no soportado", response.json()["detail"])

    def test_upload_accepts_audio_files(self):
        with mock.patch("builtins.open", mock.mock_open()):
            response = self.client.post(
                "/upload",
                data={"transcription_mode": "local"},
                files={"file": ("audio.mp3", b"fake-mp3", "audio/mpeg")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("job_id", response.json())

    def test_analyze_rejects_invalid_model(self):
        response = self.client.post(
            "/analyze",
            json={
                "text": "contenido",
                "prompt": "resume",
                "model": "modelo-invalido",
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_analyze_accepts_gemini_model(self):
        response = self.client.post(
            "/analyze",
            json={
                "text": "contenido",
                "prompt": "resume",
                "model": "gemini-1.5-flash",
            },
        )
        self.assertEqual(response.status_code, 200)

    def test_analyze_raises_error_if_gemini_key_is_missing(self):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
            if "main" in sys.modules:
                del sys.modules["main"]
            main = importlib.import_module("main")
            client = TestClient(main.app, headers={"X-API-Token": "test-token"})
            response = client.post(
                "/analyze",
                json={
                    "text": "contenido",
                    "prompt": "resume",
                    "model": "gemini-1.5-flash",
                },
            )
            self.assertEqual(response.status_code, 502)

    def test_analyze_rate_limit(self):
        body = {
            "text": "contenido",
            "prompt": "resume",
            "model": "gemini-1.5-flash",
        }
        first = self.client.post("/analyze", json=body)
        second = self.client.post("/analyze", json=body)
        third = self.client.post("/analyze", json=body)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(third.status_code, 429)

    def test_status_cleans_expired_jobs(self):
        job_id = "expired-job"
        self.main.jobs[job_id] = {
            "id": job_id,
            "status": "completed",
            "stage": "finished",
            "start_time": time.time() - 10,
            "file": "uploads/nonexistent.mp4",
            "filename": "video.mp4",
            "mode": "local",
            "result": "texto",
            "analysis": None,
            "error": None,
        }

        response = self.client.get(f"/status/{job_id}")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn(job_id, self.main.jobs)

    def test_status_returns_processing_timings(self):
        job_id = "job-with-timings"
        self.main.jobs[job_id] = {
            "id": job_id,
            "status": "completed",
            "stage": "finished",
            "start_time": time.time(),
            "file": "uploads/nonexistent.mp4",
            "filename": "video.mp4",
            "mode": "local",
            "result": "texto",
            "analysis": None,
            "error": None,
            "timings": {"audio_extraction_seconds": 1.25},
        }

        response = self.client.get(f"/status/{job_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["timings"]["audio_extraction_seconds"], 1.25)


if __name__ == "__main__":
    unittest.main()
