import os
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from baham.config import llm_credentials
from baham.llm import call_chat, extract_completion_content


def _ollama_reachable(base_url: str = "http://localhost:11434") -> bool:
    try:
        with urllib.request.urlopen(
            f"{base_url.rstrip('/')}/api/tags", timeout=2
        ) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class LlmCredentialsTest(unittest.TestCase):
    def test_groq_sets_default_base_url(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "gsk_test",
            "OLLAMA_API_KEY": "",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            api_key, base_url = llm_credentials()
        self.assertEqual(api_key, "gsk_test")
        self.assertEqual(base_url, "https://api.groq.com/openai/v1")

    def test_openrouter_sets_default_base_url(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "sk-or-test",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            api_key, base_url = llm_credentials()
        self.assertEqual(api_key, "sk-or-test")
        self.assertEqual(base_url, "https://openrouter.ai/api/v1")

    def test_openrouter_respects_custom_base_url(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "sk-or-test",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "",
            "OPENAI_BASE_URL": "https://example.test/v1",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            api_key, base_url = llm_credentials()
        self.assertEqual(api_key, "sk-or-test")
        self.assertEqual(base_url, "https://example.test/v1")

    def test_ollama_sets_default_base_url(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "ollama",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            api_key, base_url = llm_credentials()
        self.assertEqual(api_key, "ollama")
        self.assertEqual(base_url, "http://localhost:11434/v1")

    def test_ollama_respects_custom_base_url(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "ollama",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "http://host.docker.internal:11434/v1",
        }
        with patch.dict(os.environ, env, clear=False):
            api_key, base_url = llm_credentials()
        self.assertEqual(api_key, "ollama")
        self.assertEqual(base_url, "http://host.docker.internal:11434/v1")

    def test_missing_credentials_raises(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                llm_credentials()


class CallChatErrorHandlingTest(unittest.TestCase):
    def test_raw_socket_timeout_is_reported_as_model_timeout(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "ollama",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "http://localhost:11434/v1",
            "AGENT_MODEL": "llama3:latest",
        }

        with patch.dict(os.environ, env, clear=False):
            with patch(
                "baham.llm.urllib.request.urlopen",
                side_effect=TimeoutError("timed out"),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, r"Model API timed out after 5s"
                ):
                    call_chat([{"role": "user", "content": "hi"}], timeout=5)

    def test_http_404_is_not_reported_as_connection_failure(self):
        """HTTPError subclasses URLError; 404 must surface as HTTP 404."""
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "ollama",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "http://localhost:11434/v1",
            "AGENT_MODEL": "missing-model",
        }

        def _raise_404(*_args, **_kwargs):
            raise urllib.error.HTTPError(
                url="http://localhost:11434/v1/chat/completions",
                code=404,
                msg="Not Found",
                hdrs=None,
                fp=None,
            )

        with patch.dict(os.environ, env, clear=False):
            with patch("baham.llm.urllib.request.urlopen", side_effect=_raise_404):
                with self.assertRaisesRegex(RuntimeError, r"Model API HTTP 404"):
                    call_chat([{"role": "user", "content": "hi"}], timeout=5)


class ExtractCompletionContentTest(unittest.TestCase):
    def test_missing_choices_raises_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "no completion choices"):
            extract_completion_content({"id": "resp_123"}, model="demo/model")

    def test_error_payload_raises_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "Model API error"):
            extract_completion_content(
                {"error": {"message": "Rate limit exceeded", "code": 429}},
                model="demo/model",
            )

    def test_reasoning_fallback_when_content_empty(self):
        text = extract_completion_content(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning": '{"action":"finish","args":{},"final_answer":"ok"}',
                        }
                    }
                ]
            },
            model="demo/model",
        )
        self.assertIn("finish", text)


@unittest.skipUnless(_ollama_reachable(), "Ollama is not running locally")
class OllamaIntegrationTest(unittest.TestCase):
    def test_call_chat_against_local_ollama(self):
        env = {
            "OPENAI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "OLLAMA_API_KEY": "ollama",
            "OPENAI_BASE_URL": "",
            "OLLAMA_BASE_URL": "http://localhost:11434/v1",
            "AGENT_MODEL": "llama3.2:1b",
        }
        with patch.dict(os.environ, env, clear=False):
            result = call_chat(
                [{"role": "user", "content": "Reply with exactly: pong"}],
                timeout=120,
            )
        self.assertIn("content", result)
        self.assertTrue(result["content"].strip())


if __name__ == "__main__":
    unittest.main()
