import importlib
import os
import shutil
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
        cls.main.ai_service.generate_response = lambda text, prompt, model="gpt-5.4-mini": "ok"
        cls.main.ai_service.generate_student_guide = lambda text, model="gpt-5.4-mini": "guide"
        cls.client = TestClient(cls.main.app, headers={"X-API-Token": "test-token"})

    def setUp(self):
        self.main.jobs.clear()
        self.main.rate_limit_store.clear()
        self.main.upload_sessions.clear()
        self.main.note_sessions.clear()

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

    def test_upload_accepts_browser_note_recordings(self):
        with mock.patch("builtins.open", mock.mock_open()):
            response = self.client.post(
                "/upload",
                data={"transcription_mode": "local"},
                files={"file": ("notas.webm", b"fake-webm", "video/webm")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("job_id", response.json())

    def test_upload_accepts_gemini_transcription_mode(self):
        with mock.patch("builtins.open", mock.mock_open()):
            response = self.client.post(
                "/upload",
                data={"transcription_mode": "gemini"},
                files={"file": ("audio.mp3", b"fake-mp3", "audio/mpeg")},
            )

        self.assertEqual(response.status_code, 200)
        job_id = response.json()["job_id"]
        self.assertEqual(self.main.jobs[job_id]["mode"], "gemini")

    def test_upload_normalizes_legacy_cloud_mode_to_openai(self):
        with mock.patch("builtins.open", mock.mock_open()):
            response = self.client.post(
                "/upload",
                data={"transcription_mode": "cloud"},
                files={"file": ("audio.mp3", b"fake-mp3", "audio/mpeg")},
            )

        self.assertEqual(response.status_code, 200)
        job_id = response.json()["job_id"]
        self.assertEqual(self.main.jobs[job_id]["mode"], "openai")

    def test_chunk_upload_writes_final_file_without_reassembly_parts(self):
        init_response = self.client.post(
            "/upload/init",
            json={
                "filename": "video.mp4",
                "file_size": 8,
                "total_chunks": 2,
                "chunk_size": 4,
                "transcription_mode": "local",
            },
        )
        self.assertEqual(init_response.status_code, 200)
        upload_id = init_response.json()["upload_id"]

        first = self.client.post(
            f"/upload/chunk/{upload_id}?chunk_index=1",
            content=b"efgh",
            headers={"Content-Type": "application/octet-stream", "X-API-Token": "test-token"},
        )
        second = self.client.post(
            f"/upload/chunk/{upload_id}?chunk_index=0",
            content=b"abcd",
            headers={"Content-Type": "application/octet-stream", "X-API-Token": "test-token"},
        )
        complete = self.client.post(f"/upload/complete/{upload_id}")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(complete.status_code, 200)

        job_id = complete.json()["job_id"]
        final_path = self.main.jobs[job_id]["file"]
        with open(final_path, "rb") as file:
            self.assertEqual(file.read(), b"abcdefgh")
        self.assertFalse(os.path.exists(os.path.join("uploads", "chunk_uploads", upload_id, "000000.part")))

        if os.path.exists(final_path):
            os.remove(final_path)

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
                "model": "gemini-3.5-flash",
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
                    "model": "gemini-3.5-flash",
                },
            )
            self.assertEqual(response.status_code, 502)

    def test_analyze_rate_limit(self):
        body = {
            "text": "contenido",
            "prompt": "resume",
            "model": "gemini-3.5-flash",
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

    def test_local_process_completes_even_if_chunk_cleanup_is_denied(self):
        job_id = "cleanup-denied-job"
        self.main.jobs[job_id] = {
            "id": job_id,
            "status": "uploaded",
            "stage": "ready",
            "start_time": time.time(),
            "file": "uploads/nonexistent.mp4",
            "filename": "video.mp4",
            "mode": "local",
            "result": None,
            "analysis": None,
            "error": None,
            "timings": {},
        }
        chunks_dir = os.path.join("uploads", f"chunks_{job_id}")

        def fake_extract_audio(_source, output_pattern, segment_time=300):
            os.makedirs(chunks_dir, exist_ok=True)
            with open(output_pattern.replace("%03d", "000"), "wb") as audio_file:
                audio_file.write(b"audio")
            return True

        with mock.patch.object(self.main.transcription_service, "extract_audio", side_effect=fake_extract_audio), \
                mock.patch.object(
                    self.main.transcription_service,
                    "transcribe_local",
                    return_value={"text": "texto transcrito", "segments": []},
                ), \
                mock.patch.object(shutil, "rmtree", side_effect=PermissionError("locked")):
            response = self.client.post(f"/start_process/{job_id}", data={"auto_delete": "false"})

        status_response = self.client.get(f"/status/{job_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(status_response.status_code, 200)
        self.assertEqual(status_response.json()["status"], "completed")
        self.assertEqual(status_response.json()["stage"], "finished")
        self.assertEqual(status_response.json()["result"], "texto transcrito")
        self.assertIsNone(status_response.json()["error"])
        if os.path.exists(chunks_dir):
            shutil.rmtree(chunks_dir, ignore_errors=True)

    def test_gemini_process_uses_long_segments_to_reduce_api_requests(self):
        job_id = "gemini-long-segments"
        self.main.jobs[job_id] = {
            "id": job_id, "status": "uploaded", "stage": "ready",
            "start_time": time.time(), "file": "uploads/nonexistent.mp4",
            "filename": "video.mp4", "mode": "gemini", "result": None,
            "analysis": None, "error": None, "timings": {},
        }
        chunks_dir = os.path.join("uploads", f"chunks_{job_id}")

        def fake_extract_audio(_source, output_pattern, segment_time=300):
            self.assertEqual(segment_time, self.main.GEMINI_TRANSCRIPTION_SEGMENT_SECONDS)
            os.makedirs(chunks_dir, exist_ok=True)
            with open(output_pattern.replace("%03d", "000"), "wb") as audio_file:
                audio_file.write(b"audio")

        with mock.patch.object(self.main.transcription_service, "extract_audio", side_effect=fake_extract_audio), \
                mock.patch.object(
                    self.main.transcription_service,
                    "transcribe_gemini",
                    return_value={"text": "texto", "segments": []},
                ):
            response = self.client.post(f"/start_process/{job_id}", data={"auto_delete": "false"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.main.jobs[job_id]["status"], "completed")

    def test_notes_device_parser_reads_dshow_audio_names(self):
        output = '''
        [dshow @ 000] "Stereo Mix (Realtek Audio)" (audio)
        [dshow @ 000]   Alternative name "@device_cm_{abc}\\wave_{123}"
        [dshow @ 000] "Cable Output (VB-Audio Virtual Cable)" (audio)
        [dshow @ 000] "Integrated Camera" (video)
        '''

        devices = self.main._parse_dshow_audio_devices(output)

        self.assertEqual(
            devices,
            [
                {"label": "Stereo Mix (Realtek Audio)", "value": "@device_cm_{abc}\\wave_{123}"},
                {"label": "Cable Output (VB-Audio Virtual Cable)", "value": "Cable Output (VB-Audio Virtual Cable)"}
            ]
        )

    def test_notes_start_requires_device_name(self):
        response = self.client.post(
            "/notes/start",
            json={"device_name": "", "transcription_mode": "local"},
        )

        self.assertEqual(response.status_code, 400)

    def test_notes_start_creates_recording_session(self):
        fake_process = mock.Mock()
        fake_process.poll.return_value = None

        with mock.patch.object(self.main.subprocess, "Popen", return_value=fake_process):
            response = self.client.post(
                "/notes/start",
                json={"device_name": "Stereo Mix", "transcription_mode": "local"},
            )

        self.assertEqual(response.status_code, 200)
        session_id = response.json()["session_id"]
        self.assertIn(session_id, self.main.note_sessions)
        self.assertEqual(self.main.note_sessions[session_id]["status"], "recording")

    def test_notes_stop_starts_background_transcription(self):
        session_id = "note-session"
        self.main.note_sessions[session_id] = {
            "id": session_id,
            "status": "recording",
            "stage": "recording",
            "start_time": time.time(),
            "device": "Stereo Mix",
            "mode": "local",
            "dir": "uploads/live_notes/note-session",
            "process": mock.Mock(),
            "result": None,
            "error": None,
            "current_chunk": 0,
            "total_chunks": 0,
            "timings": {},
        }

        with mock.patch.object(self.main, "_stop_recording_process") as stop_mock, \
                mock.patch.object(self.main, "_transcribe_note_session") as transcribe_mock:
            response = self.client.post(f"/notes/stop/{session_id}")

        self.assertEqual(response.status_code, 200)
        stop_mock.assert_called_once()
        transcribe_mock.assert_called_once_with(session_id)
        self.assertEqual(self.main.note_sessions[session_id]["status"], "processing")


if __name__ == "__main__":
    unittest.main()
