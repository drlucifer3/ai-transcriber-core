import uvicorn
import webbrowser
import threading
import os
import shutil
import uuid
import time
import sys
import re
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
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY no encontrada. Crea un archivo .env con tu API key.")

APP_API_TOKEN = os.getenv("APP_API_TOKEN")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8002"))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "86400"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
ALLOWED_TRANSCRIPTION_MODES = {"local", "cloud"}
ALLOWED_SUMMARY_MODELS = {"gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"}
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

app = FastAPI(title="AI Transcriber Core - Student Edition")

# Initialize Services
transcription_service = TranscriptionService(api_key=OPENAI_API_KEY)
ai_service = AIService(api_key=OPENAI_API_KEY)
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

class SummaryRequest(BaseModel):
    text: str
    prompt: str = ""
    model: str = "gpt-4o"
    job_id: str = None

class ExportRequest(BaseModel):
    job_id: str
    include_analysis: bool = True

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

@app.get("/")
async def read_root():
    with open(resource_path("static/index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/upload")
def upload_video(request: Request, file: UploadFile = File(...), transcription_mode: str = Form("local")):
    _cleanup_expired_jobs()
    _enforce_api_access(request)
    _enforce_rate_limit(request, scope="upload", limit=10, window_seconds=60)

    if not _is_supported_media_file(file.filename):
        allowed_formats = ", ".join(sorted(ext.lstrip(".").upper() for ext in ALLOWED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado. Usa uno de: {allowed_formats}"
        )
    if transcription_mode not in ALLOWED_TRANSCRIPTION_MODES:
        raise HTTPException(status_code=400, detail="Modo de transcripción inválido")

    uploads_dir = "uploads"
    if not os.path.exists(uploads_dir):
        os.makedirs(uploads_dir)

    job_id = str(uuid.uuid4())
    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join(uploads_dir, f"{job_id}_{safe_filename}")
    
    try:
        with open(file_path, "wb") as buffer:
            bytes_written = 0
            while True:
                chunk = file.file.read(1024 * 1024)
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

    jobs[job_id] = {
        'id': job_id,
        'status': 'uploaded',
        'stage': 'ready',
        'start_time': time.time(),
        'file': file_path,
        'filename': file.filename,
        'mode': transcription_mode,
        'result': None,
        'analysis': None,
        'error': None
    }
    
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
            # 1. Chunking
            chunks_dir = os.path.join("uploads", f"chunks_{job_id}")
            if not os.path.exists(chunks_dir): os.makedirs(chunks_dir)
            
            chunk_pattern = os.path.join(chunks_dir, "chunk_%03d.mp3")
            transcription_service.extract_audio(job['file'], chunk_pattern)
            
            # 2. Transcribe
            audio_files = sorted([os.path.join(chunks_dir, f) for f in os.listdir(chunks_dir) if f.endswith('.mp3')])
            job['total_chunks'] = len(audio_files)
            
            def progress(current, total):
                job['current_chunk'] = current
                job['stage'] = f'transcribing_{current}_of_{total}'

            if job['mode'] == "local":
                result = transcription_service.transcribe_local(audio_files, progress_callback=progress)
            else:
                result = transcription_service.transcribe_cloud(audio_files, progress_callback=progress)
            
            job['result'] = result['text']
            job['status'] = 'completed'
            job['stage'] = 'finished'
            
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
        "error": job['error']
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
