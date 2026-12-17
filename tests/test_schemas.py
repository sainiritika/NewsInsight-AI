
import pytest

from pydantic import ValidationError
from schemas import ArticleAnalysis


def valid_analysis_data():

    return {
        "summary": "Google announced new AI features.",
        "category": "Technology",
        "sentiment": "Positive",
        "entities": {
            "people": ["Sundar Pichai"],
            "organizations": ["Google"],
            "locations": ["USA"]
        }
    }


def test_valid_article_analysis():

    result = ArticleAnalysis.model_validate(
        valid_analysis_data()
    )

    assert result.category == "Technology"
    assert result.sentiment == "Positive"
    assert result.entities.organizations == ["Google"]


def test_valid_category_values():

    for category in [
        "Politics",
        "Sports",
        "Technology",
        "Business"
    ]:

        data = valid_analysis_data()
        data["category"] = category

        result = ArticleAnalysis.model_validate(data)

        assert result.category == category


def test_invalid_category():

    data = valid_analysis_data()

    data["category"] = "Entertainment"

    with pytest.raises(ValidationError):

        ArticleAnalysis.model_validate(data)


def test_invalid_sentiment():

    data = valid_analysis_data()

    data["sentiment"] = "Very Good"

    with pytest.raises(ValidationError):

        ArticleAnalysis.model_validate(data)


def test_missing_summary():

    data = valid_analysis_data()

    del data["summary"]

    with pytest.raises(ValidationError):

        ArticleAnalysis.model_validate(data)


def test_missing_entities():

    data = valid_analysis_data()

    del data["entities"]

    with pytest.raises(ValidationError):

        ArticleAnalysis.model_validate(data)


def test_empty_entity_lists():

    data = valid_analysis_data()

    data["entities"] = {
        "people": [],
        "organizations": [],
        "locations": []
    }

    result = ArticleAnalysis.model_validate(data)

    assert result.entities.people == []
    assert result.entities.organizations == []
    assert result.entities.locations == []
