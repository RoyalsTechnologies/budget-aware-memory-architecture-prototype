"""call_chat refuses an Ollama reply whose prompt was clipped to the context window."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from baham import llm


class _Resp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def _fake_ollama(prompt_tokens: int, ctx: int = 4096):
    def urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/api/ps"):
            return _Resp({"models": [{"name": "qwen2:1.5b", "context_length": ctx}]})
        return _Resp(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens + 5,
                },
            }
        )

    return urlopen


class OllamaTruncationGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        llm._ollama_ctx_cache.clear()

    def _call(self, prompt_tokens: int, provider: str = "ollama") -> dict:
        with (
            patch.object(
                llm, "llm_credentials", return_value=("k", "http://ollama:11434/v1")
            ),
            patch.object(llm, "llm_provider_name", return_value=provider),
            patch("urllib.request.urlopen", side_effect=_fake_ollama(prompt_tokens)),
        ):
            return llm.call_chat(
                [{"role": "user", "content": "hi"}], model="qwen2:1.5b"
            )

    def test_prompt_at_context_cap_raises(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError, "truncated the prompt to its 4096-token"
        ):
            self._call(4092)

    def test_prompt_within_window_passes(self) -> None:
        self.assertEqual(self._call(2500)["content"], "ok")

    def test_untagged_model_matches_latest_tag(self) -> None:
        def urlopen(req, timeout=None):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/ps"):
                return _Resp(
                    {
                        "models": [
                            {"name": "llama3.2-3b-64k:latest", "context_length": 65536}
                        ]
                    }
                )
            return _Resp(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 65530, "total_tokens": 65535},
                }
            )

        with (
            patch.object(
                llm, "llm_credentials", return_value=("k", "http://o:11434/v1")
            ),
            patch.object(llm, "llm_provider_name", return_value="ollama"),
            patch("urllib.request.urlopen", side_effect=urlopen),
        ):
            with self.assertRaisesRegex(RuntimeError, "65536-token"):
                llm.call_chat(
                    [{"role": "user", "content": "hi"}], model="llama3.2-3b-64k"
                )

    def test_hosted_provider_is_not_checked(self) -> None:
        self.assertEqual(self._call(4092, provider="openrouter")["content"], "ok")


if __name__ == "__main__":
    unittest.main()
