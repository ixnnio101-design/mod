from types import SimpleNamespace

import pytest

from nexus import research


def test_research_fetch_closes_streamed_response_and_session(monkeypatch):
    state = {"response_closed": False, "session_closed": False}

    class Response:
        is_redirect = False
        headers = {"Content-Type": "text/html; charset=utf-8"}
        encoding = "utf-8"
        url = "https://example.org/page"
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size):
            yield b"<html><title>Example</title><main>Useful content</main></html>"
        def close(self):
            state["response_closed"] = True

    class Session:
        def __init__(self):
            self.headers = {}
        def get(self, *args, **kwargs):
            return Response()
        def close(self):
            state["session_closed"] = True

    monkeypatch.setattr(research, "validate_public_url", lambda url: url)
    monkeypatch.setattr(research.requests, "Session", Session)

    title, text = research.fetch_page("https://example.org/page")

    assert title == "Example"
    assert text == "Useful content"
    assert state == {"response_closed": True, "session_closed": True}


def test_research_rejects_non_global_dns_results(monkeypatch):
    monkeypatch.setattr(
        research.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("10.0.0.8", 80))],
    )
    with pytest.raises(ValueError, match="локальным"):
        research.validate_public_url("http://internal.example")
