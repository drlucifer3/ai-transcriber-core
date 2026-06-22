import uvicorn
import webbrowser
import threading
import os
import shutil
import uuid
import time
import sys
import re
import math
import subprocess
from threading import Lock
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form, Request
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from dotenv import load_dotenv
import truststore

# Los SDK cloud usan OpenSSL por defecto. En Windows eso puede ignorar
# certificados corporativos que el sistema operativo si reconoce.
truststore.inject_into_ssl()

# Import our new services
from services.transcription_service import TranscriptionService
from services.ai_service import AIService
from services.export_service import ExportService

# Load environment variables
load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not OPENAI_API_KEY and not GOOGLE_API_KEY:
    raise ValueError("Ni OPENAI_API_KEY ni GOOGLE_API_KEY fueron encontradas. Debes configurar al menos una.")

APP_API_TOKEN = os.getenv("APP_API_TOKEN")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8002"))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "86400"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
ALLOWED_TRANSCRIPTION_MODES = {"local", "openai", "gemini", "cloud"}
ALLOWED_SUMMARY_MODELS = {
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
}
DEFAULT_SUMMARY_MODEL = os.getenv("OPENAI_SUMMARY_MODEL", "gpt-5.4-mini")
if DEFAULT_SUMMARY_MODEL not in ALLOWED_SUMMARY_MODELS:
    DEFAULT_SUMMARY_MODEL = "gpt-5.4-mini"
TRANSCRIPTION_SEGMENT_SECONDS = int(os.getenv("TRANSCRIPTION_SEGMENT_SECONDS", "300"))
GEMINI_TRANSCRIPTION_SEGMENT_SECONDS = int(os.getenv("GEMINI_TRANSCRIPTION_SEGMENT_SECONDS", "3600"))
LOCAL_WHISPER_MODEL = os.getenv("LOCAL_WHISPER_MODEL", "small")
LOCAL_WHISPER_LANGUAGE = os.getenv("LOCAL_WHISPER_LANGUAGE", "es")
LOCAL_WHISPER_INITIAL_PROMPT = os.getenv(
    "LOCAL_WHISPER_INITIAL_PROMPT",
    "Clase universitaria en español sobre competencias digitales, Excel, Power BI, Power Query, Power Pivot, DAX, tablas de hechos, tablas de dimensiones, Google Drive, OneDrive, Microsoft y UCV.",
)
CLOUD_TRANSCRIPTION_WORKERS = int(os.getenv("CLOUD_TRANSCRIPTION_WORKERS", "3"))
GEMINI_TRANSCRIPTION_WORKERS = int(os.getenv("GEMINI_TRANSCRIPTION_WORKERS", "1"))
NOTE_CAPTURE_SEGMENT_SECONDS = int(os.getenv("NOTE_CAPTURE_SEGMENT_SECONDS", "60"))
ALLOWED_UPLOAD_EXTENSIONS = {
    ".mp4",
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".flac",
    ".wma",
    ".webm",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    _cleanup_orphan_upload_parts()
    _cleanup_orphan_note_parts()
    _cleanup_orphan_transcription_chunks()
    yield

app = FastAPI(title="AI Transcriber Core - Student Edition", lifespan=lifespan)

# Initialize Services
transcription_service = TranscriptionService(api_key=OPENAI_API_KEY, google_api_key=GOOGLE_API_KEY)
ai_service = AIService(openai_api_key=OPENAI_API_KEY, google_api_key=GOOGLE_API_KEY)
export_service = ExportService()

# Helper for PyInstaller
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# Static files
app.mount("/static", StaticFiles(directory=resource_path("static")), name="static")

# Jobs storage
jobs = {}
rate_limit_store = {}
upload_sessions = {}
note_sessions = {}

CHUNK_UPLOAD_DIR = os.path.join("uploads", "chunk_uploads")
NOTES_DIR = os.path.join("uploads", "live_notes")
DEFAULT_CHUNK_BYTES = int(os.getenv("UPLOAD_CHUNK_MB", "8")) * 1024 * 1024
MAX_UPLOAD_CHUNKS = int(os.getenv("MAX_UPLOAD_CHUNKS", "1000"))

class SummaryRequest(BaseModel):
    text: str
    prompt: str = ""
    model: str = DEFAULT_SUMMARY_MODEL
    job_id: str = None

class ExportRequest(BaseModel):
    job_id: str
    include_analysis: bool = True

class ChunkUploadInitRequest(BaseModel):
    filename: str
    file_size: int
    total_chunks: int
    chunk_size: int = DEFAULT_CHUNK_BYTES
    transcription_mode: str = "local"

class NoteStartRequest(BaseModel):
    device_name: str
    transcription_mode: str = "local"

def _extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    if not auth_header:
        return None
    match = re.match(r"^\s*Bearer\s+(.+)\s*$", auth_header, flags=re.IGNORECASE)
    return match.group(1) if match else None

def _enforce_api_access(request: Request):
    client_host = request.client.host if request.client else None
    if APP_API_TOKEN:
        token = request.headers.get("x-api-token") or _extract_bearer_token(request.headers.get("authorization"))
        if token != APP_API_TOKEN:
            raise HTTPException(status_code=401, detail="Unauthorized")
        return

    if client_host not in {"127.0.0.1", "::1"}:
        raise HTTPException(
            status_code=403,
            detail="Acceso remoto bloqueado. Configura APP_API_TOKEN para habilitar clientes remotos."
        )

def _cleanup_expired_jobs():
    now = time.time()
    expired_job_ids = [
        job_id for job_id, job in jobs.items()
        if (now - job.get("start_time", now)) > JOB_TTL_SECONDS
    ]

    for job_id in expired_job_ids:
        job = jobs.pop(job_id, None)
        if not job:
            continue

        file_path = job.get("file")
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass

        chunks_dir = os.path.join("uploads", f"chunks_{job_id}")
        if os.path.exists(chunks_dir):
            try:
                shutil.rmtree(chunks_dir)
            except Exception:
                pass

    expired_upload_ids = [
        upload_id for upload_id, session in upload_sessions.items()
        if (now - session.get("start_time", now)) > JOB_TTL_SECONDS
    ]

    for upload_id in expired_upload_ids:
        session = upload_sessions.pop(upload_id, None)
        upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
        if os.path.exists(upload_dir):
            try:
                shutil.rmtree(upload_dir)
            except Exception:
                pass
        if session:
            for path_key in ("assembly_path", "final_path"):
                path = session.get(path_key)
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    expired_note_ids = [
        note_id for note_id, session in note_sessions.items()
        if (now - session.get("start_time", now)) > JOB_TTL_SECONDS
    ]

    for note_id in expired_note_ids:
        session = note_sessions.pop(note_id, None)
        if not session:
            continue
        _stop_recording_process(session.get("process"))
        note_dir = session.get("dir")
        if note_dir and os.path.exists(note_dir):
            try:
                shutil.rmtree(note_dir)
            except Exception:
                pass

def _cleanup_orphan_upload_parts():
    if not os.path.exists(CHUNK_UPLOAD_DIR):
        orphan_uploads = [
            os.path.join("uploads", name)
            for name in os.listdir("uploads")
            if name.endswith(".uploading")
        ] if os.path.exists("uploads") else []
        for path in orphan_uploads:
            try:
                os.remove(path)
            except Exception:
                pass
        return

    active_upload_ids = set(upload_sessions.keys())
    for name in os.listdir(CHUNK_UPLOAD_DIR):
        upload_dir = os.path.join(CHUNK_UPLOAD_DIR, name)
        if name in active_upload_ids or not os.path.isdir(upload_dir):
            continue
        _remove_dir_best_effort(upload_dir)

    if os.path.exists("uploads"):
        for name in os.listdir("uploads"):
            if not name.endswith(".uploading"):
                continue
            path = os.path.join("uploads", name)
            try:
                os.remove(path)
            except Exception:
                pass

def _cleanup_orphan_transcription_chunks():
    """Remove chunk directories left by an interrupted previous server run."""
    if not os.path.exists("uploads"):
        return
    for name in os.listdir("uploads"):
        path = os.path.join("uploads", name)
        if name.startswith("chunks_") and os.path.isdir(path):
            _remove_dir_best_effort(path)

def _cleanup_orphan_note_parts():
    if not os.path.exists(NOTES_DIR):
        return

    active_note_ids = set(note_sessions.keys())
    for name in os.listdir(NOTES_DIR):
        note_dir = os.path.join(NOTES_DIR, name)
        if name in active_note_ids or not os.path.isdir(note_dir):
            continue
        _remove_dir_best_effort(note_dir)

def _enforce_rate_limit(request: Request, scope: str, limit: Optional[int] = None, window_seconds: Optional[int] = None):
    client_host = request.client.host if request.client else "unknown"
    now = time.time()
    max_requests = limit or RATE_LIMIT_REQUESTS
    window = window_seconds or RATE_LIMIT_WINDOW_SECONDS
    key = (client_host, scope)

    timestamps = rate_limit_store.get(key, [])
    timestamps = [ts for ts in timestamps if (now - ts) < window]
    if len(timestamps) >= max_requests:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    timestamps.append(now)
    rate_limit_store[key] = timestamps

def _is_supported_media_file(filename: str) -> bool:
    extension = os.path.splitext(filename or "")[1].lower()
    return extension in ALLOWED_UPLOAD_EXTENSIONS

def _safe_upload_filename(filename: str) -> str:
    safe_filename = os.path.basename(filename or "").strip()
    if not safe_filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido")
    return safe_filename

def _validate_upload_metadata(filename: str, file_size: int, total_chunks: int, transcription_mode: str):
    if not _is_supported_media_file(filename):
        allowed_formats = ", ".join(sorted(ext.lstrip(".").upper() for ext in ALLOWED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado. Usa uno de: {allowed_formats}"
        )
    if transcription_mode not in ALLOWED_TRANSCRIPTION_MODES:
        raise HTTPException(status_code=400, detail="Modo de transcripción inválido")
    if file_size <= 0:
        raise HTTPException(status_code=400, detail="Tamaño de archivo inválido")
    if file_size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Archivo demasiado grande. Máximo permitido: {MAX_UPLOAD_MB}MB"
        )
    if total_chunks <= 0 or total_chunks > MAX_UPLOAD_CHUNKS:
        raise HTTPException(status_code=400, detail="Cantidad de chunks inválida")

def _normalize_transcription_mode(transcription_mode: str) -> str:
    return "openai" if transcription_mode == "cloud" else transcription_mode

def _register_uploaded_job(job_id: str, file_path: str, filename: str, transcription_mode: str):
    transcription_mode = _normalize_transcription_mode(transcription_mode)
    jobs[job_id] = {
        'id': job_id,
        'status': 'uploaded',
        'stage': 'ready',
        'start_time': time.time(),
        'file': file_path,
        'filename': filename,
        'mode': transcription_mode,
        'result': None,
        'analysis': None,
        'error': None,
        'timings': {}
    }

def _remove_dir_best_effort(path: str):
    if not os.path.exists(path):
        return
    for _ in range(3):
        try:
            shutil.rmtree(path)
            return
        except PermissionError:
            time.sleep(0.25)
        except Exception:
            return

def _received_chunk_indexes(upload_id: str, session: dict) -> set[int]:
    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    received = set(session.get("received", set()))
    if not os.path.exists(upload_dir):
        return received

    total_chunks = session["total_chunks"]
    marker_dir = os.path.join(upload_dir, "received")
    if os.path.exists(marker_dir):
        for filename in os.listdir(marker_dir):
            if not filename.endswith(".ok"):
                continue
            try:
                index = int(filename[:-3])
            except ValueError:
                continue
            if 0 <= index < total_chunks:
                received.add(index)

    if not received:
        for filename in os.listdir(upload_dir):
            if not filename.endswith(".part"):
                continue
            try:
                index = int(filename[:-5])
            except ValueError:
                continue
            if 0 <= index < total_chunks:
                received.add(index)

    session["received"] = received
    return received

def _create_sized_file(path: str, file_size: int):
    with open(path, "wb") as file:
        if file_size > 0:
            file.seek(file_size - 1)
            file.write(b"\0")

def _record_timing(job: dict, name: str, started_at: float):
    job.setdefault("timings", {})[name] = round(time.perf_counter() - started_at, 2)

def _parse_dshow_audio_devices(ffmpeg_output: str) -> list[dict]:
    devices = []
    current_device = None
    for line in ffmpeg_output.splitlines():
        device_match = re.search(r'"(.+?)"\s+\(audio\)', line)
        if device_match:
            current_device = {"label": device_match.group(1), "value": device_match.group(1)}
            devices.append(current_device)
            continue

        alt_match = re.search(r'Alternative name "(.+?)"', line)
        if alt_match and current_device:
            current_device["value"] = alt_match.group(1)
            current_device = None
    return devices

def _list_audio_capture_devices() -> list[dict]:
    command = [
        transcription_service.ffmpeg_path,
        "-hide_banner",
        "-list_devices",
        "true",
        "-f",
        "dshow",
        "-i",
        "dummy",
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
    output = f"{result.stdout}\n{result.stderr}"
    return _parse_dshow_audio_devices(output)

def _read_text_best_effort(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            return file.read().strip()
    except Exception:
        return ""

def _stop_recording_process(process):
    if not process or process.poll() is not None:
        return

    try:
        if process.stdin:
            process.stdin.write(b"q\n")
            process.stdin.flush()
        process.wait(timeout=5)
        return
    except Exception:
        pass

    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass

def _register_note_job(session_id: str, session: dict):
    jobs[session_id] = {
        'id': session_id,
        'status': 'completed',
        'stage': 'finished',
        'start_time': session.get("start_time", time.time()),
        'file': None,
        'filename': f"notas_{session_id}.mp3",
        'mode': session.get("mode", "local"),
        'result': session.get("result"),
        'analysis': None,
        'error': None,
        'timings': session.get("timings", {})
    }

def _transcribe_note_session(session_id: str):
    session = note_sessions.get(session_id)
    if not session:
        return

    try:
        processing_started_at = time.perf_counter()
        note_dir = session["dir"]
        audio_files = sorted(
            os.path.join(note_dir, name)
            for name in os.listdir(note_dir)
            if name.endswith(".mp3") and os.path.getsize(os.path.join(note_dir, name)) > 0
        )
        session["total_chunks"] = len(audio_files)
        if not audio_files:
            raise RuntimeError("No se capturó audio. Revisa que el dispositivo elegido esté recibiendo sonido.")

        def progress(current, total):
            session["current_chunk"] = current
            session["stage"] = f"transcribing_{current}_of_{total}"

        transcription_started_at = time.perf_counter()
        if session["mode"] == "local":
            result = transcription_service.transcribe_local(
                audio_files,
                model_name=LOCAL_WHISPER_MODEL,
                segment_time=NOTE_CAPTURE_SEGMENT_SECONDS,
                progress_callback=progress,
                language=LOCAL_WHISPER_LANGUAGE,
                initial_prompt=LOCAL_WHISPER_INITIAL_PROMPT,
            )
        elif session["mode"] == "gemini":
            result = transcription_service.transcribe_gemini(
                audio_files,
                progress_callback=progress,
                max_workers=GEMINI_TRANSCRIPTION_WORKERS
            )
        else:
            result = transcription_service.transcribe_cloud(
                audio_files,
                progress_callback=progress,
                max_workers=CLOUD_TRANSCRIPTION_WORKERS
            )

        session["timings"]["transcription_seconds"] = round(time.perf_counter() - transcription_started_at, 2)
        session["timings"]["total_processing_seconds"] = round(time.perf_counter() - processing_started_at, 2)
        session["result"] = result["text"]
        session["status"] = "completed"
        session["stage"] = "finished"
        _register_note_job(session_id, session)
        _remove_dir_best_effort(note_dir)
    except Exception as e:
        session["status"] = "failed"
        session["stage"] = "failed"
        session["error"] = str(e)
        _remove_dir_best_effort(session.get("dir"))

@app.get("/")
async def read_root():
    with open(resource_path("static/index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/notes/devices")
def get_note_devices(request: Request):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="notes_devices", limit=20, window_seconds=60)

    try:
        devices = _list_audio_capture_devices()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"No se pudieron leer dispositivos de audio: {e}")

    return {"devices": devices}

@app.post("/notes/start")
def start_note_capture(request: Request, req: NoteStartRequest):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="notes_start", limit=20, window_seconds=60)

    device_name = (req.device_name or "").strip()
    if not device_name:
        raise HTTPException(status_code=400, detail="Selecciona un dispositivo de audio")
    if req.transcription_mode not in ALLOWED_TRANSCRIPTION_MODES:
        raise HTTPException(status_code=400, detail="Modo de transcripción inválido")

    session_id = str(uuid.uuid4())
    note_dir = os.path.join(NOTES_DIR, session_id)
    os.makedirs(note_dir, exist_ok=True)
    output_pattern = os.path.join(note_dir, "chunk_%03d.mp3")
    ffmpeg_log_path = os.path.join(note_dir, "ffmpeg_error.log")
    command = [
        transcription_service.ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "dshow",
        "-i",
        f"audio={device_name}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        "-f",
        "segment",
        "-segment_time",
        str(NOTE_CAPTURE_SEGMENT_SECONDS),
        "-reset_timestamps",
        "1",
        "-y",
        output_pattern,
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    try:
        ffmpeg_log = open(ffmpeg_log_path, "w", encoding="utf-8", errors="replace")
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=ffmpeg_log,
            creationflags=creationflags
        )
        ffmpeg_log.close()
    except Exception as e:
        _remove_dir_best_effort(note_dir)
        raise HTTPException(status_code=500, detail=f"No se pudo iniciar la captura: {e}")

    time.sleep(0.5)
    if process.poll() is not None:
        error_detail = _read_text_best_effort(ffmpeg_log_path)
        _remove_dir_best_effort(note_dir)
        raise HTTPException(
            status_code=500,
            detail=error_detail or "FFmpeg se detuvo al iniciar. Revisa el dispositivo seleccionado."
        )

    note_sessions[session_id] = {
        "id": session_id,
        "status": "recording",
        "stage": "recording",
        "start_time": time.time(),
        "device": device_name,
        "mode": _normalize_transcription_mode(req.transcription_mode),
        "dir": note_dir,
        "ffmpeg_log": ffmpeg_log_path,
        "process": process,
        "result": None,
        "error": None,
        "current_chunk": 0,
        "total_chunks": 0,
        "timings": {},
    }

    return {"session_id": session_id, "status": "recording"}

@app.post("/notes/stop/{session_id}")
def stop_note_capture(request: Request, session_id: str, background_tasks: BackgroundTasks):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="notes_stop", limit=30, window_seconds=60)

    session = note_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión de notas no encontrada")
    if session["status"] not in {"recording", "failed"}:
        return {"message": "La sesión ya está en procesamiento", "status": session["status"]}

    recording_seconds = round(time.time() - session.get("start_time", time.time()), 2)
    _stop_recording_process(session.get("process"))
    session["process"] = None
    session["status"] = "processing"
    session["stage"] = "preparing"
    session["timings"]["recording_seconds"] = recording_seconds
    background_tasks.add_task(_transcribe_note_session, session_id)
    return {"message": "Captura detenida. Transcripción iniciada", "status": "processing"}

@app.get("/notes/status/{session_id}")
def get_note_status(request: Request, session_id: str):
    _cleanup_expired_jobs()
    _enforce_api_access(request)

    session = note_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión de notas no encontrada")

    if session["status"] == "recording":
        note_dir = session["dir"]
        if os.path.exists(note_dir):
            session["total_chunks"] = len([name for name in os.listdir(note_dir) if name.endswith(".mp3")])
        process = session.get("process")
        if process and process.poll() is not None and session.get("total_chunks", 0) == 0:
            session["status"] = "failed"
            session["stage"] = "failed"
            error_detail = _read_text_best_effort(session.get("ffmpeg_log"))
            session["error"] = error_detail or "FFmpeg se detuvo sin capturar audio. Revisa el dispositivo seleccionado."

    return {
        "session_id": session_id,
        "status": session["status"],
        "stage": session["stage"],
        "device": session["device"],
        "current_chunk": session.get("current_chunk", 0),
        "total_chunks": session.get("total_chunks", 0),
        "result": session.get("result"),
        "error": session.get("error"),
        "timings": session.get("timings", {}),
    }

@app.post("/upload")
def upload_video(request: Request, file: UploadFile = File(...), transcription_mode: str = Form("local")):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload", limit=10, window_seconds=60)

    safe_filename = _safe_upload_filename(file.filename)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_UPLOAD_BYTES + (2 * 1024 * 1024):
        raise HTTPException(
            status_code=413,
            detail=f"Archivo demasiado grande. Máximo permitido: {MAX_UPLOAD_MB}MB"
        )
    _validate_upload_metadata(safe_filename, 1, 1, transcription_mode)

    uploads_dir = "uploads"
    if not os.path.exists(uploads_dir):
        os.makedirs(uploads_dir)

    job_id = str(uuid.uuid4())
    file_path = os.path.join(uploads_dir, f"{job_id}_{safe_filename}")
    
    try:
        with open(file_path, "wb") as buffer:
            bytes_written = 0
            while True:
                chunk = file.file.read(DEFAULT_CHUNK_BYTES)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Archivo demasiado grande. Máximo permitido: {MAX_UPLOAD_MB}MB"
                    )
                buffer.write(chunk)
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error guardando archivo: {e}")
    finally:
        file.file.close()

    _register_uploaded_job(job_id, file_path, safe_filename, transcription_mode)
    
    return {"job_id": job_id}

@app.post("/upload/init")
def init_chunk_upload(request: Request, req: ChunkUploadInitRequest):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload_init", limit=30, window_seconds=60)

    safe_filename = _safe_upload_filename(req.filename)
    if req.chunk_size <= 0:
        raise HTTPException(status_code=400, detail="Tamaño de chunk inválido")
    _validate_upload_metadata(safe_filename, req.file_size, req.total_chunks, req.transcription_mode)

    expected_chunks = math.ceil(req.file_size / max(req.chunk_size, 1))
    if expected_chunks != req.total_chunks:
        raise HTTPException(status_code=400, detail="Metadatos de chunks inconsistentes")

    os.makedirs("uploads", exist_ok=True)
    upload_id = str(uuid.uuid4())
    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    marker_dir = os.path.join(upload_dir, "received")
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(marker_dir, exist_ok=True)

    job_id = str(uuid.uuid4())
    final_path = os.path.join("uploads", f"{job_id}_{safe_filename}")
    assembly_path = f"{final_path}.uploading"
    _create_sized_file(assembly_path, req.file_size)

    upload_sessions[upload_id] = {
        "id": upload_id,
        "job_id": job_id,
        "filename": safe_filename,
        "file_size": req.file_size,
        "total_chunks": req.total_chunks,
        "chunk_size": req.chunk_size,
        "mode": req.transcription_mode,
        "final_path": final_path,
        "assembly_path": assembly_path,
        "start_time": time.time(),
        "received": set(),
        "lock": Lock(),
    }

    return {
        "upload_id": upload_id,
        "chunk_size": req.chunk_size,
        "total_chunks": req.total_chunks,
    }

@app.post("/upload/chunk/{upload_id}")
async def upload_chunk(
    request: Request,
    upload_id: str,
    chunk_index: int
):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload_chunk", limit=800, window_seconds=60)

    session = upload_sessions.get(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload no encontrado")

    total_chunks = session["total_chunks"]
    if chunk_index < 0 or chunk_index >= total_chunks:
        raise HTTPException(status_code=400, detail="Índice de chunk inválido")

    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    marker_dir = os.path.join(upload_dir, "received")
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(marker_dir, exist_ok=True)
    marker_path = os.path.join(marker_dir, f"{chunk_index:06d}.ok")
    tmp_marker_path = f"{marker_path}.tmp"
    assembly_path = session["assembly_path"]

    max_chunk_size = session["chunk_size"]
    bytes_written = 0
    expected_size = min(max_chunk_size, session["file_size"] - (chunk_index * max_chunk_size))
    offset = chunk_index * max_chunk_size

    try:
        with session["lock"]:
            if chunk_index in session["received"] or os.path.exists(marker_path):
                session["received"].add(chunk_index)
                return {
                    "received": len(session["received"]),
                    "total_chunks": total_chunks,
                }
            session.setdefault("in_progress", set()).add(chunk_index)

        with open(assembly_path, "r+b") as buffer:
            buffer.seek(offset)
            async for data in request.stream():
                if not data:
                    continue
                bytes_written += len(data)
                if bytes_written > max_chunk_size:
                    raise HTTPException(status_code=413, detail="Chunk demasiado grande")
                buffer.write(data)

        if bytes_written != expected_size:
            raise HTTPException(status_code=400, detail="Tamaño de chunk inválido")

        with open(tmp_marker_path, "w", encoding="ascii") as marker:
            marker.write(str(bytes_written))
        os.replace(tmp_marker_path, marker_path)

        with session["lock"]:
            session["received"].add(chunk_index)
            session.setdefault("in_progress", set()).discard(chunk_index)
            session["start_time"] = time.time()
    except Exception as e:
        with session["lock"]:
            session.setdefault("in_progress", set()).discard(chunk_index)
        if os.path.exists(tmp_marker_path):
            os.remove(tmp_marker_path)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error guardando chunk: {e}")

    return {
        "received": len(session["received"]),
        "total_chunks": total_chunks,
    }

@app.get("/upload/status/{upload_id}")
def get_chunk_upload_status(request: Request, upload_id: str):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload_status", limit=240, window_seconds=60)

    session = upload_sessions.get(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload no encontrado")

    received = _received_chunk_indexes(upload_id, session)
    return {
        "upload_id": upload_id,
        "received": sorted(received),
        "received_count": len(received),
        "total_chunks": session["total_chunks"],
    }

@app.post("/upload/complete/{upload_id}")
def complete_chunk_upload(request: Request, upload_id: str):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload_complete", limit=30, window_seconds=60)

    session = upload_sessions.get(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload no encontrado")

    total_chunks = session["total_chunks"]
    received = _received_chunk_indexes(upload_id, session)
    if len(received) != total_chunks:
        raise HTTPException(status_code=400, detail="Faltan chunks por subir")

    job_id = session["job_id"]
    final_path = session["final_path"]
    assembly_path = session["assembly_path"]
    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    upload_completed = False

    try:
        if not os.path.exists(assembly_path):
            raise HTTPException(status_code=400, detail="Archivo temporal de subida no encontrado")
        if os.path.getsize(assembly_path) != session["file_size"]:
            raise HTTPException(status_code=400, detail="El tamaño final no coincide con el archivo original")

        os.replace(assembly_path, final_path)
        _register_uploaded_job(job_id, final_path, session["filename"], session["mode"])
        upload_sessions.pop(upload_id, None)
        upload_completed = True
    except Exception as e:
        if os.path.exists(final_path):
            os.remove(final_path)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error ensamblando archivo: {e}")

    if upload_completed:
        _remove_dir_best_effort(upload_dir)

    return {"job_id": job_id}

@app.post("/start_process/{job_id}")
def start_process(request: Request, job_id: str, background_tasks: BackgroundTasks, auto_delete: bool = Form(False)):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="start_process", limit=20, window_seconds=60)

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    job['status'] = 'processing'
    job['stage'] = 'preparing'
    
    def process_task():
        chunks_dir = os.path.join("uploads", f"chunks_{job_id}")
        try:
            job_started_at = time.perf_counter()
            # 1. Chunking
            if not os.path.exists(chunks_dir): os.makedirs(chunks_dir)
            
            chunk_pattern = os.path.join(chunks_dir, "chunk_%03d.mp3")
            job['stage'] = 'extracting_audio'
            extraction_started_at = time.perf_counter()
            segment_seconds = (
                GEMINI_TRANSCRIPTION_SEGMENT_SECONDS
                if job['mode'] == "gemini"
                else TRANSCRIPTION_SEGMENT_SECONDS
            )
            transcription_service.extract_audio(
                job['file'],
                chunk_pattern,
                segment_time=segment_seconds
            )
            _record_timing(job, "audio_extraction_seconds", extraction_started_at)
            
            # 2. Transcribe
            audio_files = sorted([os.path.join(chunks_dir, f) for f in os.listdir(chunks_dir) if f.endswith('.mp3')])
            job['total_chunks'] = len(audio_files)
            
            def progress(current, total):
                job['current_chunk'] = current
                job['stage'] = f'transcribing_{current}_of_{total}'

            transcription_started_at = time.perf_counter()
            if job['mode'] == "local":
                result = transcription_service.transcribe_local(
                    audio_files,
                    model_name=LOCAL_WHISPER_MODEL,
                    segment_time=TRANSCRIPTION_SEGMENT_SECONDS,
                    progress_callback=progress,
                    language=LOCAL_WHISPER_LANGUAGE,
                    initial_prompt=LOCAL_WHISPER_INITIAL_PROMPT,
                )
            elif job['mode'] == "gemini":
                result = transcription_service.transcribe_gemini(
                    audio_files,
                    progress_callback=progress,
                    max_workers=GEMINI_TRANSCRIPTION_WORKERS
                )
            else:
                result = transcription_service.transcribe_cloud(
                    audio_files,
                    progress_callback=progress,
                    max_workers=CLOUD_TRANSCRIPTION_WORKERS
                )
            _record_timing(job, "transcription_seconds", transcription_started_at)
            
            job['result'] = result['text']
            job['status'] = 'completed'
            job['stage'] = 'finished'
            _record_timing(job, "total_processing_seconds", job_started_at)
            
            _remove_dir_best_effort(chunks_dir)
            if auto_delete and os.path.exists(job['file']):
                try:
                    os.remove(job['file'])
                except Exception:
                    pass
             
        except Exception as e:
            if job.get('status') == 'completed' and job.get('result'):
                job['stage'] = 'finished'
                job['error'] = None
                _remove_dir_best_effort(chunks_dir)
            else:
                job['status'] = 'failed'
                job['stage'] = 'failed'
                job['error'] = str(e)
                _remove_dir_best_effort(chunks_dir)

    background_tasks.add_task(process_task)
    return {"message": "Proceso iniciado"}

@app.get("/status/{job_id}")
def get_status(request: Request, job_id: str):
    _cleanup_expired_jobs()
    _enforce_api_access(request)

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return {
        "status": job['status'],
        "stage": job['stage'],
        "current_chunk": job.get('current_chunk', 0),
        "total_chunks": job.get('total_chunks', 0),
        "result": job['result'],
        "analysis": job['analysis'],
        "error": job['error'],
        "timings": job.get("timings", {})
    }

@app.post("/analyze")
def analyze_content(request: Request, req: SummaryRequest):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="analyze", limit=RATE_LIMIT_REQUESTS, window_seconds=RATE_LIMIT_WINDOW_SECONDS)

    if req.model not in ALLOWED_SUMMARY_MODELS:
        raise HTTPException(status_code=400, detail="Modelo no permitido")

    try:
        if not req.job_id or req.job_id not in jobs:
            # Allow free-form analysis if no job_id, but prompt is required
            analysis = ai_service.generate_response(req.text, req.prompt or "Resume este contenido", req.model)
            return {"analysis": analysis}
        
        job = jobs[req.job_id]
        if req.prompt:
            analysis = ai_service.generate_response(job['result'], req.prompt, req.model)
        else:
            # Default student guide
            analysis = ai_service.generate_student_guide(job['result'], req.model)
        
        job['analysis'] = analysis
        return {"analysis": analysis}
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

@app.post("/export")
def export_markdown(request: Request, req: ExportRequest):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="export", limit=20, window_seconds=60)

    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[req.job_id]
    metadata = {
        "title": f"Clase: {job['filename']}",
        "date": time.strftime("%Y-%m-%d %H:%M")
    }
    
    analysis_text = job['analysis'] if req.include_analysis else None
    file_path = export_service.to_markdown(
        f"estudio_{req.job_id}", 
        job['result'], 
        analysis=analysis_text,
        metadata=metadata
    )
    
    return FileResponse(file_path, filename=f"clase_{job['filename']}.md")

if __name__ == "__main__":
    def open_browser():
        time.sleep(1.5)
        webbrowser.open(f"http://127.0.0.1:{APP_PORT}")

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host=APP_HOST, port=APP_PORT, log_level="info")
