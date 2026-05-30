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
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form, Request
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from dotenv import load_dotenv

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
ALLOWED_TRANSCRIPTION_MODES = {"local", "cloud"}
ALLOWED_SUMMARY_MODELS = {"gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo", "gemini-1.5-pro", "gemini-1.5-flash"}
TRANSCRIPTION_SEGMENT_SECONDS = int(os.getenv("TRANSCRIPTION_SEGMENT_SECONDS", "300"))
LOCAL_WHISPER_MODEL = os.getenv("LOCAL_WHISPER_MODEL", "base")
CLOUD_TRANSCRIPTION_WORKERS = int(os.getenv("CLOUD_TRANSCRIPTION_WORKERS", "3"))
ALLOWED_UPLOAD_EXTENSIONS = {
    ".mp4",
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".flac",
    ".wma",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    _cleanup_orphan_upload_parts()
    yield

app = FastAPI(title="AI Transcriber Core - Student Edition", lifespan=lifespan)

# Initialize Services
transcription_service = TranscriptionService(api_key=OPENAI_API_KEY)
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

CHUNK_UPLOAD_DIR = os.path.join("uploads", "chunk_uploads")
DEFAULT_CHUNK_BYTES = int(os.getenv("UPLOAD_CHUNK_MB", "8")) * 1024 * 1024
MAX_UPLOAD_CHUNKS = int(os.getenv("MAX_UPLOAD_CHUNKS", "1000"))

class SummaryRequest(BaseModel):
    text: str
    prompt: str = ""
    model: str = "gpt-4o"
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
        upload_sessions.pop(upload_id, None)
        upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
        if os.path.exists(upload_dir):
            try:
                shutil.rmtree(upload_dir)
            except Exception:
                pass

def _cleanup_orphan_upload_parts():
    if not os.path.exists(CHUNK_UPLOAD_DIR):
        return

    active_upload_ids = set(upload_sessions.keys())
    for name in os.listdir(CHUNK_UPLOAD_DIR):
        upload_dir = os.path.join(CHUNK_UPLOAD_DIR, name)
        if name in active_upload_ids or not os.path.isdir(upload_dir):
            continue
        _remove_dir_best_effort(upload_dir)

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

def _register_uploaded_job(job_id: str, file_path: str, filename: str, transcription_mode: str):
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

def _record_timing(job: dict, name: str, started_at: float):
    job.setdefault("timings", {})[name] = round(time.perf_counter() - started_at, 2)

@app.get("/")
async def read_root():
    with open(resource_path("static/index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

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

    upload_id = str(uuid.uuid4())
    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    os.makedirs(upload_dir, exist_ok=True)

    upload_sessions[upload_id] = {
        "id": upload_id,
        "filename": safe_filename,
        "file_size": req.file_size,
        "total_chunks": req.total_chunks,
        "chunk_size": req.chunk_size,
        "mode": req.transcription_mode,
        "start_time": time.time(),
        "received": set(),
    }

    return {
        "upload_id": upload_id,
        "chunk_size": req.chunk_size,
        "total_chunks": req.total_chunks,
    }

@app.post("/upload/chunk/{upload_id}")
def upload_chunk(
    request: Request,
    upload_id: str,
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...)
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
    os.makedirs(upload_dir, exist_ok=True)
    part_path = os.path.join(upload_dir, f"{chunk_index:06d}.part")
    tmp_path = f"{part_path}.tmp"

    max_chunk_size = session["chunk_size"]
    bytes_written = 0

    try:
        with open(tmp_path, "wb") as buffer:
            while True:
                data = chunk.file.read(1024 * 1024)
                if not data:
                    break
                bytes_written += len(data)
                if bytes_written > max_chunk_size:
                    raise HTTPException(status_code=413, detail="Chunk demasiado grande")
                buffer.write(data)
        os.replace(tmp_path, part_path)
        session["received"].add(chunk_index)
        session["start_time"] = time.time()
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error guardando chunk: {e}")
    finally:
        chunk.file.close()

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

    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)

    job_id = str(uuid.uuid4())
    final_path = os.path.join(uploads_dir, f"{job_id}_{session['filename']}")
    upload_dir = os.path.join(CHUNK_UPLOAD_DIR, upload_id)
    bytes_written = 0
    upload_completed = False

    try:
        with open(final_path, "wb") as final_file:
            for index in range(total_chunks):
                part_path = os.path.join(upload_dir, f"{index:06d}.part")
                if not os.path.exists(part_path):
                    raise HTTPException(status_code=400, detail=f"Falta el chunk {index}")
                with open(part_path, "rb") as part_file:
                    shutil.copyfileobj(part_file, final_file, length=1024 * 1024)
                bytes_written += os.path.getsize(part_path)

        if bytes_written != session["file_size"]:
            raise HTTPException(status_code=400, detail="El tamaño final no coincide con el archivo original")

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
        try:
            job_started_at = time.perf_counter()
            # 1. Chunking
            chunks_dir = os.path.join("uploads", f"chunks_{job_id}")
            if not os.path.exists(chunks_dir): os.makedirs(chunks_dir)
            
            chunk_pattern = os.path.join(chunks_dir, "chunk_%03d.mp3")
            job['stage'] = 'extracting_audio'
            extraction_started_at = time.perf_counter()
            transcription_service.extract_audio(
                job['file'],
                chunk_pattern,
                segment_time=TRANSCRIPTION_SEGMENT_SECONDS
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
                    progress_callback=progress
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
            
            # Cleanup chunks
            if os.path.exists(chunks_dir):
                shutil.rmtree(chunks_dir)
            if auto_delete and os.path.exists(job['file']):
                os.remove(job['file'])
             
        except Exception as e:
            job['status'] = 'failed'
            job['error'] = str(e)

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
