"""call_chat retries transient 5xx upstream errors instead of aborting the task."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from baham import llm


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://x/chat/completions",
        code=code,
        msg="err",
        hdrs={},  # type: ignore[arg-type]
        fp=io.BytesIO(b"upstream busy"),
    )


class _OkResponse:
    def __init__(self) -> None:
        self._body = json.dumps(
            {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 3}}
        ).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _OkResponse:
        return self

    def __exit__(self, *a: object) -> None:
        return None


class CallChatRetryTest(unittest.TestCase):
    def test_503_then_success_is_retried(self) -> None:
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(503)  # transient: must be retried
            return _OkResponse()

        with (
            patch.object(llm, "llm_credentials", return_value=("k", "http://x")),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("time.sleep", return_value=None),
        ):
            out = llm.call_chat([{"role": "user", "content": "hi"}], model="m")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(out["content"], "ok")

    def test_long_5xx_outage_is_ridden_out(self) -> None:
        calls = {"n": 0}
        sleeps: list[float] = []

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] < llm.MAX_ATTEMPTS:
                raise _http_error(503)
            return _OkResponse()

        with (
            patch.object(llm, "llm_credentials", return_value=("k", "http://x")),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("time.sleep", side_effect=sleeps.append),
        ):
            out = llm.call_chat([{"role": "user", "content": "hi"}], model="m")
        self.assertEqual(out["content"], "ok")
        self.assertGreaterEqual(sum(sleeps), 120.0)
        self.assertLessEqual(max(sleeps), llm.MAX_BACKOFF_S)

    def test_404_is_not_retried(self) -> None:
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            raise _http_error(404)  # permanent: must NOT be retried

        with (
            patch.object(llm, "llm_credentials", return_value=("k", "http://x")),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("time.sleep", return_value=None),
        ):
            with self.assertRaises(RuntimeError):
                llm.call_chat([{"role": "user", "content": "hi"}], model="m")
        self.assertEqual(calls["n"], 1)


if __name__ == "__main__":
    unittest.main()
