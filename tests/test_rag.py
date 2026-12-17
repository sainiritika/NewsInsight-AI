
import pytest

from rag_service import split_into_chunks


def test_empty_text():
    assert split_into_chunks("") == []


def test_single_chunk():
    text = "A" * 300

    chunks = split_into_chunks(text)

    assert len(chunks) == 1
    assert len(chunks[0]) == 300


def test_multiple_chunks():
    text = "A" * 1200

    chunks = split_into_chunks(
        text,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3
    assert [len(chunk) for chunk in chunks] == [
        500, 500, 400
    ]


def test_overlap():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = split_into_chunks(
        text,
        chunk_size=10,
        overlap=3
    )

    assert chunks[0][-3:] == chunks[1][:3]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_into_chunks("hello", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_into_chunks(
            "hello",
            chunk_size=10,
            overlap=10
        )
