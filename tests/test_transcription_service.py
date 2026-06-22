import os
import tempfile
import unittest
from unittest import mock

from services.transcription_service import TranscriptionService


class _FakeTranscript:
    def __init__(self, text):
        self.text = text


class _FakeTranscriptions:
    def __init__(self):
        self.models = []

    def create(self, model, file):
        self.models.append(model)
        return _FakeTranscript(os.path.basename(file.name))


class _FakeAudio:
    def __init__(self):
        self.transcriptions = _FakeTranscriptions()


class _FakeClient:
    def __init__(self):
        self.audio = _FakeAudio()


class _FakeGeminiFile:
    def __init__(self, name, source):
        self.name = name
        self.source = source


class _FakeGeminiResponse:
    def __init__(self, text):
        self.text = text


class _FakeGeminiFiles:
    def __init__(self):
        self.uploaded = []
        self.deleted = []

    def upload(self, file):
        uploaded = _FakeGeminiFile(f"files/{os.path.basename(file)}", file)
        self.uploaded.append(uploaded)
        return uploaded

    def delete(self, name):
        self.deleted.append(name)


class _FakeGeminiModels:
    def __init__(self):
        self.models = []

    def generate_content(self, model, contents):
        self.models.append(model)
        uploaded_file = contents[1]
        return _FakeGeminiResponse(os.path.basename(uploaded_file.source))


class _FakeGeminiClient:
    def __init__(self):
        self.files = _FakeGeminiFiles()
        self.models = _FakeGeminiModels()


class TestTranscriptionService(unittest.TestCase):
    def test_extract_audio_uses_small_mono_segments(self):
        service = TranscriptionService(api_key=None, ffmpeg_path="ffmpeg")
        fake_stream = mock.Mock()
        fake_stream.output.return_value = fake_stream
        fake_stream.overwrite_output.return_value = fake_stream

        with mock.patch("services.transcription_service.ffmpeg.input", return_value=fake_stream):
            service.extract_audio("video.mp4", "chunk_%03d.mp3", segment_time=300)

        _, kwargs = fake_stream.output.call_args
        self.assertEqual(kwargs["segment_time"], "300")
        self.assertEqual(kwargs["ac"], 1)
        self.assertEqual(kwargs["ar"], 16000)
        self.assertEqual(kwargs["audio_bitrate"], "48k")

    def test_cloud_transcription_keeps_original_chunk_order(self):
        service = TranscriptionService(api_key=None, ffmpeg_path="ffmpeg")
        service.client = _FakeClient()

        with tempfile.TemporaryDirectory() as temp_dir:
            files = []
            for name in ["chunk_000.mp3", "chunk_001.mp3", "chunk_002.mp3"]:
                path = os.path.join(temp_dir, name)
                with open(path, "wb") as audio_file:
                    audio_file.write(b"audio")
                files.append(path)

            result = service.transcribe_cloud(files, max_workers=2)

        self.assertEqual(result["text"], "chunk_000.mp3 chunk_001.mp3 chunk_002.mp3")
        self.assertEqual(
            service.client.audio.transcriptions.models,
            ["gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe"],
        )

    def test_cloud_transcription_uses_configured_openai_model(self):
        service = TranscriptionService(
            api_key=None,
            ffmpeg_path="ffmpeg",
            cloud_model="gpt-4o-transcribe",
        )
        service.client = _FakeClient()

        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "chunk_000.mp3")
            with open(audio_path, "wb") as audio_file:
                audio_file.write(b"audio")
            service.transcribe_cloud([audio_path])

        self.assertEqual(service.client.audio.transcriptions.models, ["gpt-4o-transcribe"])

    def test_gemini_transcription_keeps_original_chunk_order_and_deletes_uploads(self):
        service = TranscriptionService(api_key=None, google_api_key=None, ffmpeg_path="ffmpeg")
        service.gemini_client = _FakeGeminiClient()

        with tempfile.TemporaryDirectory() as temp_dir:
            files = []
            for name in ["chunk_000.mp3", "chunk_001.mp3", "chunk_002.mp3"]:
                path = os.path.join(temp_dir, name)
                with open(path, "wb") as audio_file:
                    audio_file.write(b"audio")
                files.append(path)

            result = service.transcribe_gemini(files, max_workers=2)

        self.assertEqual(result["text"], "chunk_000.mp3 chunk_001.mp3 chunk_002.mp3")
        self.assertEqual(
            service.gemini_client.models.models,
            ["gemini-3.5-flash", "gemini-3.5-flash", "gemini-3.5-flash"],
        )
        self.assertEqual(
            sorted(service.gemini_client.files.deleted),
            ["files/chunk_000.mp3", "files/chunk_001.mp3", "files/chunk_002.mp3"],
        )

    def test_gemini_transcription_uses_configured_model(self):
        service = TranscriptionService(
            api_key=None,
            google_api_key=None,
            ffmpeg_path="ffmpeg",
            gemini_model="gemini-3.1-flash-lite",
        )
        service.gemini_client = _FakeGeminiClient()

        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "chunk_000.mp3")
            with open(audio_path, "wb") as audio_file:
                audio_file.write(b"audio")
            service.transcribe_gemini([audio_path])

        self.assertEqual(service.gemini_client.models.models, ["gemini-3.1-flash-lite"])

    def test_gemini_retries_transient_internal_errors(self):
        service = TranscriptionService(api_key=None, google_api_key=None, ffmpeg_path="ffmpeg")
        service.gemini_client = _FakeGeminiClient()
        uploaded_file = _FakeGeminiFile("files/chunk.mp3", "chunk.mp3")
        service.gemini_client.models.generate_content = mock.Mock(
            side_effect=[RuntimeError("500 INTERNAL"), _FakeGeminiResponse("texto")]
        )

        with mock.patch("services.transcription_service.time.sleep") as sleep:
            response = service._generate_gemini_transcript(uploaded_file)

        self.assertEqual(response.text, "texto")
        self.assertEqual(service.gemini_client.models.generate_content.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_local_transcription_skips_empty_audio_tensor_chunks(self):
        service = TranscriptionService(api_key=None, ffmpeg_path="ffmpeg")
        fake_model = mock.Mock()
        fake_model.transcribe.side_effect = [
            {"text": "primera parte", "segments": [{"start": 0, "end": 1}]},
            RuntimeError(
                "cannot reshape tensor of 0 elements into shape [1, 0, 8, -1] "
                "because the unspecified dimension size -1 can be any value and is ambiguous"
            ),
            {"text": "ultima parte", "segments": [{"start": 0, "end": 2}]},
        ]

        with mock.patch.object(service, "_get_local_model", return_value=fake_model):
            result = service.transcribe_local(
                ["chunk_000.mp3", "chunk_001.mp3", "chunk_002.mp3"],
                segment_time=300,
            )

        self.assertEqual(result["text"], "primera parte\n\nultima parte")
        self.assertEqual(result["skipped_empty_chunks"], 1)
        self.assertEqual(result["segments"][1]["start"], 600)
        first_call = fake_model.transcribe.call_args_list[0]
        self.assertEqual(first_call.kwargs["language"], "es")
        self.assertEqual(first_call.kwargs["task"], "transcribe")
        self.assertTrue(first_call.kwargs["word_timestamps"])

    def test_local_transcription_limits_obvious_repetition_loops(self):
        cleaned = TranscriptionService._clean_local_transcript(
            "y y y y y y continuamos. La pausa termina. La pausa termina. La pausa termina."
        )

        self.assertEqual(cleaned, "y y continuamos. La pausa termina.")


if __name__ == "__main__":
    unittest.main()
