import os
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from baham.config import llm_credentials
from baham.llm import call_chat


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
