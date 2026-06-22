import unittest

from services.ai_service import AIService


class _FakeOpenAIResponse:
    output_text = "respuesta openai"


class _FakeResponses:
    def __init__(self):
        self.call_args = None

    def create(self, **kwargs):
        self.call_args = kwargs
        return _FakeOpenAIResponse()


class _FakeOpenAIClient:
    def __init__(self):
        self.responses = _FakeResponses()


class _FakeGeminiResponse:
    text = "respuesta gemini"


class _FakeGeminiModels:
    def __init__(self):
        self.call_args = None

    def generate_content(self, **kwargs):
        self.call_args = kwargs
        return _FakeGeminiResponse()


class _FakeGeminiClient:
    def __init__(self):
        self.models = _FakeGeminiModels()


class TestAIService(unittest.TestCase):
    def test_openai_uses_responses_api(self):
        service = AIService(openai_api_key=None, google_api_key=None)
        service.openai_client = _FakeOpenAIClient()

        result = service.generate_response("texto", "resume", model="gpt-5.4-mini")

        self.assertEqual(result, "respuesta openai")
        self.assertEqual(service.openai_client.responses.call_args["model"], "gpt-5.4-mini")
        self.assertIn("tutor experto", service.openai_client.responses.call_args["instructions"])

    def test_gemini_uses_google_genai_client(self):
        service = AIService(openai_api_key=None, google_api_key=None)
        service.gemini_client = _FakeGeminiClient()

        result = service.generate_response("texto", "resume", model="gemini-3.5-flash")

        self.assertEqual(result, "respuesta gemini")
        self.assertEqual(service.gemini_client.models.call_args["model"], "gemini-3.5-flash")
        self.assertIn("Contexto:", service.gemini_client.models.call_args["contents"])


if __name__ == "__main__":
    unittest.main()
