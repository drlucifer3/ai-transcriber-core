import os
import sys
from dotenv import load_dotenv

# Add current directory to path
sys.path.append(os.getcwd())

from services.ai_service import AIService

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
google_key = os.getenv("GOOGLE_API_KEY")

print(f"OpenAI Key exist: {bool(openai_key)}")
print(f"Google Key exist: {bool(google_key)}")

ai = AIService(openai_api_key=openai_key, google_api_key=google_key)

print("\nTesting OpenAI GPT-5.4 Mini...")
try:
    res = ai.generate_response("Hola, esto es una prueba.", "Di 'OpenAI funcionando'", model="gpt-5.4-mini")
    print(f"Response: {res}")
except Exception as e:
    print(f"Error OpenAI: {e}")

print("\nTesting Gemini...")
try:
    res = ai.generate_response("Hola, esto es una prueba.", "Di 'Gemini funcionando'", model="gemini-3.5-flash")
    print(f"Response: {res}")
except Exception as e:
    print(f"Error Gemini: {e}")
