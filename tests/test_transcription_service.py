import os
import tempfile
import unittest
from unittest import mock

from services.transcription_service import TranscriptionService


class _FakeTranscript:
    def __init__(self, text):
        self.text = text


class _FakeTranscriptions:
    def create(self, model, file):
        return _FakeTranscript(os.path.basename(file.name))


class _FakeAudio:
    transcriptions = _FakeTranscriptions()


class _FakeClient:
    audio = _FakeAudio()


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


if __name__ == "__main__":
    unittest.main()
