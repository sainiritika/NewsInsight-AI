
import numpy as np

import embedding_service


def test_empty_text_embedding():

    result = embedding_service.generate_embeddings("")

    assert result == []


def test_whitespace_embedding():

    result = embedding_service.generate_embeddings("   ")
   
    

    assert result == []


def test_generate_embeddings(monkeypatch):

    class FakeModel:

        def encode(self, text):
            return np.array([0.1, 0.2, 0.3])

    monkeypatch.setattr(
        embedding_service,
        "get_model",
        lambda: FakeModel()
    )

    result = embedding_service.generate_embeddings(
        "Artificial Intelligence"
    )

    assert len(result) == 3
    assert result[0] == 0.1


def test_get_model_lazy_loading(monkeypatch):

    calls = []

    class FakeModel:

        pass

    def fake_sentence_transformer(model_name):

        calls.append(model_name)

        return FakeModel()

    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        fake_sentence_transformer
    )

    monkeypatch.setattr(
        embedding_service,
        "_model",
        None
    )

    first_model = embedding_service.get_model()
    second_model = embedding_service.get_model()

    assert first_model is second_model
    assert len(calls) == 1


def test_calculate_similarity(monkeypatch):

    embeddings = {
        "Article A": [1.0, 0.0],
        "Article B": [1.0, 0.0]
    }

    monkeypatch.setattr(
        embedding_service,
        "generate_embeddings",
        lambda text: embeddings[text]
    )

    result = embedding_service.calculate_similarity(
        "Article A",
        "Article B"
    )

    assert isinstance(result, float)
    assert result == 1.0
