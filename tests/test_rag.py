
import pytest

from rag_service import (
    split_into_chunks,
    create_chunk_embeddings,
    retrieve_relevant_chunks,
    build_rag_prompt
)


# -------------------------
# 1. CHUNKING TESTS
# -------------------------

def test_empty_text():

    assert split_into_chunks("") == []


def test_whitespace_text():

    assert split_into_chunks("   ") == []


def test_short_text():

    text = "AI is growing."

    assert split_into_chunks(text) == [text]


def test_long_text():

    text = "A" * 1200

    chunks = split_into_chunks(
        text,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_chunk_overlap():

    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = split_into_chunks(
        text,
        chunk_size=10,
        overlap=3
    )

    assert chunks[0][-3:] == chunks[1][:3]


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        split_into_chunks(
            "Article",
            chunk_size=0
        )


def test_negative_overlap():

    with pytest.raises(ValueError):

        split_into_chunks(
            "Article",
            chunk_size=10,
            overlap=-1
        )


def test_overlap_equal_to_chunk_size():

    with pytest.raises(ValueError):

        split_into_chunks(
            "Article",
            chunk_size=10,
            overlap=10
        )


# -------------------------
# 2. CREATE CHUNK EMBEDDINGS
# -------------------------

def test_create_chunk_embeddings(monkeypatch):

    import rag_service

    fake_embedding = [0.1, 0.2, 0.3]

    def fake_generate_embeddings(text):

        return fake_embedding

    monkeypatch.setattr(
        rag_service,
        "generate_embeddings",
        fake_generate_embeddings
    )

    articles = [
        {
            "id": 1,
            "title": "AI News",
            "content": "Artificial intelligence is growing."
        }
    ]

    result = create_chunk_embeddings(
        articles,
        chunk_size=500,
        overlap=100
    )

    assert len(result) == 1

    assert result[0]["article_id"] == 1
    assert result[0]["article_title"] == "AI News"
    assert result[0]["chunk_id"] == 1
    assert result[0]["embedding"] == fake_embedding


def test_create_chunk_embeddings_empty_article(monkeypatch):

    import rag_service

    monkeypatch.setattr(
        rag_service,
        "generate_embeddings",
        lambda text: [0.1, 0.2]
    )

    articles = [
        {
            "id": 1,
            "title": "Empty Article",
            "content": ""
        }
    ]

    result = create_chunk_embeddings(articles)

    assert result == []


# -------------------------
# 3. RETRIEVAL TESTS
# -------------------------

def test_empty_question():

    result = retrieve_relevant_chunks(
        "",
        []
    )

    assert result == []


def test_empty_chunk_data():

    result = retrieve_relevant_chunks(
        "What is AI?",
        []
    )

    assert result == []


def test_invalid_top_k():

    with pytest.raises(ValueError):

        retrieve_relevant_chunks(
            "What is AI?",
            [],
            top_k=0
        )


def test_retrieve_relevant_chunks(monkeypatch):

    import rag_service

    # Question embedding
    # Same vector as first chunk
    monkeypatch.setattr(
        rag_service,
        "generate_embeddings",
        lambda text: [1.0, 0.0]
    )

    chunk_data = [
        {
            "article_id": 1,
            "article_title": "AI Article",
            "chunk_id": 1,
            "text": "Artificial intelligence.",
            "embedding": [1.0, 0.0]
        },
        {
            "article_id": 2,
            "article_title": "Sports Article",
            "chunk_id": 1,
            "text": "Football match.",
            "embedding": [0.0, 1.0]
        }
    ]

    result = retrieve_relevant_chunks(
        "What is AI?",
        chunk_data,
        top_k=2,
        min_score=0.20
    )

    assert len(result) == 1

    assert result[0]["article_title"] == "AI Article"

    assert result[0]["text"] == "Artificial intelligence."

    assert result[0]["score"] > 0.20


def test_top_k_limits_results(monkeypatch):

    import rag_service

    monkeypatch.setattr(
        rag_service,
        "generate_embeddings",
        lambda text: [1.0, 0.0]
    )

    chunks = [
        {
            "article_id": i,
            "article_title": f"Article {i}",
            "chunk_id": 1,
            "text": f"Content {i}",
            "embedding": [1.0, 0.0]
        }
        for i in range(3)
    ]

    result = retrieve_relevant_chunks(
        "AI question",
        chunks,
        top_k=2,
        min_score=0.20
    )

    assert len(result) == 2


# -------------------------
# 4. RAG PROMPT TESTS
# -------------------------

def test_build_rag_prompt():

    question = "What is Google developing?"

    chunks = [
        {
            "article_title": "Google AI News",
            "text": "Google is developing Gemini AI."
        }
    ]

    prompt = build_rag_prompt(
        question,
        chunks
    )

    assert question in prompt
    assert "Google AI News" in prompt
    assert "Gemini AI" in prompt
    assert "ARTICLE CONTEXT" in prompt
    assert "USER QUESTION" in prompt


def test_build_rag_prompt_multiple_articles():

    chunks = [
        {
            "article_title": "Google News",
            "text": "Google is developing Gemini."
        },
        {
            "article_title": "Microsoft News",
            "text": "Microsoft is developing Copilot."
        }
    ]

    prompt = build_rag_prompt(
        "Compare AI products.",
        chunks
    )

    assert "Google News" in prompt
    assert "Microsoft News" in prompt
    assert "Gemini" in prompt
    assert "Copilot" in prompt


def test_build_rag_prompt_empty_chunks():

    prompt = build_rag_prompt(
        "What is AI?",
        []
    )

    assert "What is AI?" in prompt
    assert "ARTICLE CONTEXT" in prompt
