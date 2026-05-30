import os
from openai import OpenAI
import google.generativeai as genai

class AIService:
    def __init__(self, openai_api_key, google_api_key):
        if openai_api_key:
            self.openai_client = OpenAI(api_key=openai_api_key)
        else:
            self.openai_client = None

        if google_api_key:
            genai.configure(api_key=google_api_key)
        
        self.google_api_key = google_api_key

    def generate_response(self, text, prompt, model="gpt-4o"):
        """
        Generic response generator for OpenAI or Gemini.
        """
        full_prompt = f"Contexto: El siguiente es un texto transcrito de un contenido educativo.\n\nTexto:\n{text[:25000]}\n\nInstrucción: {prompt}"

        try:
            if model.startswith("gemini"):
                if not self.google_api_key:
                    raise RuntimeError("GOOGLE_API_KEY no configurada.")
                
                gemini_model = genai.GenerativeModel(model)
                response = gemini_model.generate_content(full_prompt)
                return response.text
            else:
                if not self.openai_client:
                    raise RuntimeError("OPENAI_API_KEY no configurada.")
                
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "Eres un tutor experto que ayuda a estudiantes a aprender de sus clases transcritas."},
                        {"role": "user", "content": full_prompt}
                    ]
                )
                return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Error en AI Service con modelo {model}: {str(e)}") from e

    def generate_student_guide(self, text, model="gpt-4o"):
        """
        Generates a structured study guide.
        """
        prompt = (
            "Analiza la siguiente transcripción y genera una guía de estudio estructurada en Markdown que incluya:\n"
            "1. **Conceptos Clave**: Las 5-7 ideas más importantes.\n"
            "2. **Glosario**: Definiciones de términos técnicos o difíciles mencionados.\n"
            "3. **Resumen Ejecutivo**: Un resumen de 3 párrafos del contenido.\n"
            "4. **Preguntas de Autoevaluación**: 5 preguntas para que el estudiante pruebe su conocimiento."
        )
        return self.generate_response(text, prompt, model)
