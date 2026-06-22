# AI Transcriber Core

Sistema de transcripción y análisis de video con IA.

## 🚀 Características

- ✅ Transcripción de videos MP4 a texto
- ✅ Modo local (Whisper), cloud OpenAI Transcribe o cloud Gemini Audio
- ✅ Generación de resúmenes con IA (OpenAI GPT-5.x o Gemini 3.x)
- ✅ Auto-eliminación de videos procesados
- ✅ Interfaz web moderna con barra de progreso visual
- ✅ Exportación de transcripciones y resúmenes

## 📋 Requisitos

- Python 3.8+
- FFmpeg (incluido en el proyecto)
- Clave API de OpenAI (para modo cloud y resúmenes)

## 🔧 Instalación

1. **Clonar el repositorio:**
```bash
git clone https://github.com/drlucifer3/ai-transcriber-core.git
cd ai-transcriber-core
```

2. **Descargar FFmpeg:**
   - Ve a https://github.com/BtbN/FFmpeg-Builds/releases
   - Descarga `ffmpeg-master-latest-win64-gpl.zip`
   - Extrae `ffmpeg.exe` y `ffprobe.exe` a la carpeta raíz del proyecto

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

4. **Configurar variables de entorno:**
Copia `.env.example` como `.env` y completa al menos:
```bash
OPENAI_API_KEY=tu-clave-aqui
```
Opcionales de seguridad/operacion:
```bash
APP_API_TOKEN=token-opcional-para-acceso-remoto
MAX_UPLOAD_MB=6144
APP_HOST=127.0.0.1
APP_PORT=8002
JOB_TTL_SECONDS=86400
RATE_LIMIT_REQUESTS=30
RATE_LIMIT_WINDOW_SECONDS=60
UPLOAD_CHUNK_MB=16
MAX_UPLOAD_CHUNKS=1000
GEMINI_TRANSCRIPTION_SEGMENT_SECONDS=3600
LOCAL_WHISPER_MODEL=small
LOCAL_WHISPER_LANGUAGE=es
```
Si defines `APP_API_TOKEN`, el frontend debe enviarlo en header `X-API-Token`.
Puedes guardarlo en el navegador con `localStorage.setItem('apiToken', 'tu-token')`.

## ▶️ Uso

1. **Iniciar la aplicación:**
```bash
iniciar_app.bat
```
O manualmente:
```bash
uvicorn main:app --reload --port 8002
```

2. **Abrir en el navegador:**
```
http://127.0.0.1:8002
```

3. **Transcribir audio o video:**
   - Arrastra un archivo MP4, MP3, WAV, M4A, AAC, OGG, FLAC o WMA a la zona de carga
   - Selecciona modo de transcripción (Local/Cloud)
   - Selecciona modelo para resumen (OpenAI GPT-5.x o Gemini 3.x)
   - Opcionalmente marca "Eliminar video original al finalizar"
   - Clic en "INICIAR PROCESAMIENTO"

4. **Generar resumen (opcional):**
   - Una vez completada la transcripción, ingresa un prompt para la IA
   - Ejemplo: "Resume en 3 puntos clave"
   - Clic en "EJECUTAR ANÁLISIS"

## 📁 Estructura del Proyecto

```
AI Transcriber Core/
├── main.py              # Backend FastAPI
├── iniciar_app.bat      # Script de inicio
├── ffmpeg.exe           # Procesador de video
├── ffprobe.exe          # Analizador de video
├── static/
│   ├── index.html       # Interfaz web
│   └── style.css        # Estilos
└── uploads/             # Videos y transcripciones
```

## 🛠️ Tecnologías

- **Backend:** FastAPI, Python
- **Transcripción:** Whisper local, OpenAI Transcribe o Gemini Audio
- **IA:** OpenAI GPT-5.x y Gemini 3.x
- **Frontend:** HTML, CSS, JavaScript
- **Procesamiento:** FFmpeg

## 📝 Notas

- Los videos se procesan en chunks de 5 minutos para local/OpenAI y de 60 minutos para Gemini, reduciendo el consumo de solicitudes.
- Las transcripciones se guardan en la carpeta `uploads/`
- Los archivos temporales se limpian automáticamente
- El modo local usa Whisper `small`, idioma español y un glosario técnico inicial para mejorar nombres y conceptos del curso.
- En equipos NVIDIA, instala PyTorch CUDA para acelerar Whisper: `.venv\\Scripts\\python.exe -m pip install --upgrade --force-reinstall torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128`.
- El modo cloud usa `OPENAI_TRANSCRIPTION_MODEL` (`gpt-4o-mini-transcribe` por defecto)
- El modo Gemini usa `GEMINI_TRANSCRIPTION_MODEL` (`gemini-3.5-flash` por defecto)

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor abre un issue primero para discutir los cambios propuestos.

## 📄 Licencia

[Tu licencia aquí]
