
from types import SimpleNamespace

import pytest

import llm_service


def fake_usage():

    return SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150
    )


def fake_response(content):

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                )
            )
        ],
        usage=fake_usage()
    )


class FakeCompletions:

    def __init__(self, content):

        self.content = content
        self.last_kwargs = None

    def create(self, **kwargs):

        self.last_kwargs = kwargs

        return fake_response(self.content)


class FakeClient:

    def __init__(self, content):

        self.completions = FakeCompletions(content)

        self.chat = SimpleNamespace(
            completions=self.completions
        )


def valid_json_response():

    return """
    {
        "summary": "Google announced a new AI model.",
        "category": "Technology",
        "sentiment": "Positive",
        "entities": {
            "people": ["Sundar Pichai"],
            "organizations": ["Google"],
            "locations": ["USA"]
        }
    }
    """


def test_generate_response(monkeypatch):

    fake_client = FakeClient(
        valid_json_response()
    )

    monkeypatch.setattr(
        llm_service,
        "get_client",
        lambda: fake_client
    )

    result, usage = llm_service.generate_response(
        "Analyze this news article."
    )

    assert result.summary == "Google announced a new AI model."
    assert result.category == "Technology"
    assert result.sentiment == "Positive"

    assert usage.total_tokens == 150

    assert fake_client.completions.last_kwargs["model"] == (
        llm_service.MODEL_NAME
    )


def test_generate_response_invalid_json(monkeypatch):

    fake_client = FakeClient(
        '{"summary": "Invalid response"}'
    )

    monkeypatch.setattr(
        llm_service,
        "get_client",
        lambda: fake_client
    )

    with pytest.raises(Exception):

        llm_service.generate_response(
            "Analyze this article."
        )


def test_generate_answer(monkeypatch):

    fake_client = FakeClient(
        "Google is developing Gemini AI."
    )

    monkeypatch.setattr(
        llm_service,
        "get_client",
        lambda: fake_client
    )

    answer, usage = llm_service.generate_answer(
        "What is Google developing?"
    )

    assert answer == "Google is developing Gemini AI."

    assert usage.total_tokens == 150

    messages = fake_client.completions.last_kwargs["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_generate_answer_empty_response(monkeypatch):

    fake_client = FakeClient("")

    monkeypatch.setattr(
        llm_service,
        "get_client",
        lambda: fake_client
    )

    answer, usage = llm_service.generate_answer(
        "What is AI?"
    )

    assert answer == ""
    assert usage.total_tokens == 150


def test_missing_api_key(monkeypatch):

    monkeypatch.setattr(
        llm_service,
        "_client",
        None
    )

    monkeypatch.delenv(
        "GROQ_API_KEY",
        raising=False
    )

    with pytest.raises(ValueError):

        llm_service.get_client()
