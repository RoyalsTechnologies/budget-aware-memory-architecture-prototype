"""Token counts must not depend on which packages happen to be installed.

The local tokenizer used to switch to tiktoken whenever it was importable, so
the same model-free experiment reported different token means in different
environments (RQ2 knockout: 21.8 with the approximation, 61.0 with tiktoken).
The tokenizer is now an explicit choice via ``BAHAM_TOKENIZER``.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

from baham import costing


class _FakeEncoding:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text)))


class _FakeTiktoken:
    @staticmethod
    def get_encoding(name: str) -> _FakeEncoding:
        return _FakeEncoding()


class TokenizerPinningTest(unittest.TestCase):
    def setUp(self) -> None:
        costing._tiktoken_encoding.cache_clear()
        self.addCleanup(costing._tiktoken_encoding.cache_clear)

    def _env(self, value: str | None):
        env = {k: v for k, v in os.environ.items() if k != costing.TOKENIZER_ENV}
        if value is not None:
            env[costing.TOKENIZER_ENV] = value
        return patch.dict(os.environ, env, clear=True)

    def test_default_ignores_an_installed_tiktoken(self) -> None:
        with self._env(None), patch.dict(sys.modules, {"tiktoken": _FakeTiktoken}):
            self.assertEqual(costing.tokenizer_id(), costing.APPROX_TOKENIZER)
            self.assertEqual(costing.count_tokens("hello, world"), 3)

    def test_tiktoken_is_used_only_on_opt_in(self) -> None:
        with (
            self._env("tiktoken"),
            patch.dict(sys.modules, {"tiktoken": _FakeTiktoken}),
        ):
            self.assertEqual(costing.tokenizer_id(), costing.TIKTOKEN_TOKENIZER)
            self.assertEqual(costing.count_tokens("hello, world"), 12)

    def test_opt_in_without_the_package_fails_loudly(self) -> None:
        with self._env("tiktoken"), patch.dict(sys.modules, {"tiktoken": None}):
            with self.assertRaises(RuntimeError):
                costing.count_tokens("hello")

    def test_unknown_value_is_rejected(self) -> None:
        with self._env("bpe"):
            with self.assertRaises(ValueError):
                costing.tokenizer_id()


if __name__ == "__main__":
    unittest.main()
