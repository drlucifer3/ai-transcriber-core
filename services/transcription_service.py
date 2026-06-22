import os
import re
import time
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

    @staticmethod
    def _clean_local_transcript(text):
        """Limit only obvious Whisper loops while preserving normal emphasis."""
        text = re.sub(
            r"\b([^\W\d_]+)(?:\s+\1\b){3,}",
            lambda match: f"{match.group(1)} {match.group(1)}",
            text,
            flags=re.IGNORECASE | re.UNICODE,
        )
        text = re.sub(
            r"([^.!?\n]{8,}[.!?])(?:\s*\1){2,}",
            r"\1",
            text,
            flags=re.IGNORECASE,
        )
        return re.sub(r"[ \t]+", " ", text).strip()

    def transcribe_local(
        self,
        audio_files,
        model_name="small",
        segment_time=300,
        progress_callback=None,
        language="es",
        initial_prompt=None,
    ):
        model = self._get_local_model(model_name)
        full_transcript = []
        full_segments = []
        skipped_empty = 0
        
        total = len(audio_files)
        for i, file in enumerate(audio_files):
            if progress_callback:
                progress_callback(i + 1, total)
                
            try:
                result = model.transcribe(
                    file,
                    language=language or None,
                    task="transcribe",
                    initial_prompt=initial_prompt or None,
                    word_timestamps=True,
                    hallucination_silence_threshold=2.0,
                )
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
                
            text = self._clean_local_transcript(result.get("text", ""))
            if text:
                full_transcript.append(text)
            
        return {
            "text": "\n\n".join(full_transcript),
            "segments": full_segments,
            "skipped_empty_chunks": skipped_empty,
        }

    def _transcribe_cloud_file(self, file):
        try:
            with open(file, "rb") as f:
                transcript = self.client.audio.transcriptions.create(
                    model=self.cloud_model,
                    file=f
                )
                return transcript.text
        except Exception as error:
            raise RuntimeError(self._cloud_error_message("OpenAI", error)) from error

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

        try:
            uploaded_file = self.gemini_client.files.upload(file=file)
        except Exception as error:
            raise RuntimeError(self._cloud_error_message("Gemini", error)) from error
        try:
            uploaded_file = self._wait_for_gemini_file(uploaded_file)
            try:
                response = self._generate_gemini_transcript(uploaded_file)
                return (response.text or "").strip()
            except Exception as error:
                raise RuntimeError(self._cloud_error_message("Gemini", error)) from error
        finally:
            try:
                self.gemini_client.files.delete(name=uploaded_file.name)
            except Exception:
                pass

    def _wait_for_gemini_file(self, uploaded_file, timeout_seconds=180):
        """Wait until Gemini has finished preparing an uploaded media file."""
        deadline = time.monotonic() + timeout_seconds
        current_file = uploaded_file
        while True:
            state = getattr(current_file, "state", None)
            if state is None:  # Compatibility with mocks and older SDK responses.
                return current_file
            state_name = str(getattr(state, "value", state)).upper()
            if "ACTIVE" in state_name:
                return current_file
            if "FAILED" in state_name:
                detail = getattr(current_file, "error", None) or "Gemini no pudo preparar el archivo de audio."
                raise RuntimeError(str(detail))
            if time.monotonic() >= deadline:
                raise TimeoutError("Gemini tardó demasiado en preparar el archivo de audio.")
            time.sleep(2)
            current_file = self.gemini_client.files.get(name=uploaded_file.name)

    def _generate_gemini_transcript(self, uploaded_file, max_attempts=3):
        """Retry transient Gemini backend failures without uploading the chunk again."""
        for attempt in range(1, max_attempts + 1):
            try:
                return self.gemini_client.models.generate_content(
                    model=self.gemini_model,
                    contents=[
                        "Transcribe el audio completo en español. Devuelve solo la transcripción, sin resumen ni comentarios.",
                        uploaded_file,
                    ],
                )
            except Exception as error:
                message = str(error).lower()
                transient = any(token in message for token in (
                    "500", "502", "503", "504", "internal", "unavailable", "deadline_exceeded"
                ))
                if not transient or attempt == max_attempts:
                    raise
                time.sleep(min(2 ** attempt, 10))

    @staticmethod
    def _cloud_error_message(provider, error):
        message = str(error)
        normalized = message.lower()
        if "insufficient_quota" in normalized or "exceeded your current quota" in normalized:
            return f"{provider}: cuota o saldo insuficiente. Revisa la facturación y los límites del proyecto de la clave API."
        if "certificate_verify_failed" in normalized or "certificate verify failed" in normalized:
            return f"{provider}: Windows no pudo validar el certificado de la conexión segura."
        if "429" in normalized or "resource_exhausted" in normalized:
            return f"{provider}: límite temporal o cuota agotada (429). Espera y revisa los límites del proyecto."
        if "not_found" in normalized or "not found" in normalized or "404" in normalized:
            return f"{provider}: el modelo configurado no existe o la clave API no tiene acceso a él."
        if "api key" in normalized and ("invalid" in normalized or "missing" in normalized):
            return f"{provider}: la clave API no es válida o no está configurada."
        return f"{provider}: {message}"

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
