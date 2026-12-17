import os
import unittest
from pathlib import Path
from unittest.mock import patch

import api
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [
                {"message": {"content": "Notebook-grounded answer [Section 6]."}}
            ]
        }


class FakeClient:
    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers, json):
        if not url.endswith("/chat/completions"):
            raise AssertionError(f"Unexpected Groq URL: {url}")
        if headers.get("Authorization") != "Bearer test-only":
            raise AssertionError("The test API key was not forwarded")
        return FakeResponse()


class StreamlitDirectModeTests(unittest.TestCase):
    def test_localhost_api_url_uses_direct_groq_path(self):
        environment = {
            "GROQ_API_KEY": "test-only",
            "GROQ_MODEL": "openai/gpt-oss-120b",
            "GROQ_BASE_URL": "https://api.groq.com/openai/v1",
            "PANOPTICON_API_URL": "http://127.0.0.1:8000",
        }
        with patch.dict(os.environ, environment):
            with patch.object(api.httpx, "AsyncClient", FakeClient):
                app = AppTest.from_file(PROJECT_ROOT / "app.py").run()
                app.chat_input[0].set_value(
                    "How is the precision-first threshold selected?"
                ).run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(
            any("Notebook-grounded answer" in item.value for item in app.markdown)
        )


if __name__ == "__main__":
    unittest.main()
