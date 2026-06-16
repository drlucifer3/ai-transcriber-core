import os
import ffmpeg
import whisper
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from google import genai

class TranscriptionService:
    def __init__(self, api_key=None, google_api_key=None, ffmpeg_path=None, cloud_model=None, gemini_model=None):
        self.client = OpenAI(api_key=api_key) if api_key else None
        self.gemini_client = genai.Client(api_key=google_api_key) if google_api_key else None
        self.ffmpeg_path = ffmpeg_path or self._find_ffmpeg()
        self.cloud_model = cloud_model or os.getenv("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe")
        self.gemini_model = gemini_model or os.getenv("GEMINI_TRANSCRIPTION_MODEL", "gemini-3.5-flash")
        self._local_models = {}
        
    def _find_ffmpeg(self):
        # Look for ffmpeg.exe in current directory or script directory
        cwd_ffmpeg = os.path.join(os.getcwd(), "ffmpeg.exe")
        if os.path.exists(cwd_ffmpeg):
            return cwd_ffmpeg
        
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script_ffmpeg = os.path.join(script_dir, "ffmpeg.exe")
        if os.path.exists(script_ffmpeg):
            return script_ffmpeg
            
        return "ffmpeg" # Fallback to system path

    def extract_audio(self, video_path, output_pattern, segment_time=300):
        """
        Extracts audio and splits into small, transcription-friendly segments.
        Mono 16 kHz MP3 keeps files small and reduces upload/processing work.
        """
        try:
            stream = ffmpeg.input(video_path)
            stream = stream.output(
                output_pattern, 
                f='segment', 
                segment_time=str(segment_time), 
                acodec='libmp3lame', 
                ac=1,
                ar=16000,
                audio_bitrate='48k',
                reset_timestamps=1,
                **{'vn': None}
            )
            stream = stream.overwrite_output()
            stream.run(cmd=self.ffmpeg_path, capture_stdout=True, capture_stderr=True)
            return True
        except ffmpeg.Error as e:
            stderr = e.stderr.decode('utf8') if e.stderr else "No stderr"
            raise Exception(f"FFmpeg error: {stderr}")

    def _get_local_model(self, model_name):
        if model_name not in self._local_models:
            self._local_models[model_name] = whisper.load_model(model_name)
        return self._local_models[model_name]

    def _is_empty_audio_error(self, error):
        message = str(error).lower()
        return (
            "cannot reshape tensor of 0 elements" in message
            or "0 elements" in message and "ambiguous" in message
        )

    def transcribe_local(self, audio_files, model_name="base", segment_time=300, progress_callback=None):
        model = self._get_local_model(model_name)
        full_transcript = []
        full_segments = []
        skipped_empty = 0
        
        total = len(audio_files)
        for i, file in enumerate(audio_files):
            if progress_callback:
                progress_callback(i + 1, total)
                
            try:
                result = model.transcribe(file)
            except RuntimeError as error:
                if self._is_empty_audio_error(error):
                    skipped_empty += 1
                    continue
                raise
            
            # Adjust timestamps based on segment index
            offset = i * segment_time
            for seg in result.get("segments", []):
                seg["start"] += offset
                seg["end"] += offset
                full_segments.append(seg)
                
            text = result.get("text", "").strip()
            if text:
                full_transcript.append(text)
            
        return {
            "text": " ".join(full_transcript),
            "segments": full_segments,
            "skipped_empty_chunks": skipped_empty,
        }

    def _transcribe_cloud_file(self, file):
        with open(file, "rb") as f:
            transcript = self.client.audio.transcriptions.create(
                model=self.cloud_model,
                file=f
            )
            return transcript.text

    def transcribe_cloud(self, audio_files, progress_callback=None, max_workers=3):
        if not self.client:
            raise ValueError("OpenAI client not initialized (API Key missing)")
            
        total = len(audio_files)
        full_transcript = [""] * total
        completed = 0
        workers = max(1, min(max_workers, total))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_index = {
                executor.submit(self._transcribe_cloud_file, file): i
                for i, file in enumerate(audio_files)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                full_transcript[index] = future.result()
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
                
        return {
            "text": " ".join(full_transcript),
            "segments": []
        }

    def _transcribe_gemini_file(self, file):
        if not self.gemini_client:
            raise ValueError("Gemini client not initialized (API Key missing)")

        uploaded_file = self.gemini_client.files.upload(file=file)
        try:
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=[
                    "Transcribe el audio completo en español. Devuelve solo la transcripción, sin resumen ni comentarios.",
                    uploaded_file,
                ],
            )
            return (response.text or "").strip()
        finally:
            try:
                self.gemini_client.files.delete(name=uploaded_file.name)
            except Exception:
                pass

    def transcribe_gemini(self, audio_files, progress_callback=None, max_workers=2):
        if not self.gemini_client:
            raise ValueError("Gemini client not initialized (API Key missing)")

        total = len(audio_files)
        full_transcript = [""] * total
        completed = 0
        workers = max(1, min(max_workers, total))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_index = {
                executor.submit(self._transcribe_gemini_file, file): i
                for i, file in enumerate(audio_files)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                full_transcript[index] = future.result()
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)

        return {
            "text": " ".join(part for part in full_transcript if part).strip(),
            "segments": []
        }
