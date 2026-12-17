
from prompts import generate_prompt


def test_article_content_in_prompt():

    article = "Google announced a new AI model."

    prompt = generate_prompt(article)

    assert article in prompt


def test_prompt_contains_summary_instruction():

    prompt = generate_prompt("Sample article")

    assert "SUMMARY" in prompt
    assert "3-4 sentences" in prompt


def test_prompt_contains_category_instruction():

    prompt = generate_prompt("Sample article")

    assert "Politics" in prompt
    assert "Sports" in prompt
    assert "Technology" in prompt
    assert "Business" in prompt


def test_prompt_contains_sentiment_instruction():

    prompt = generate_prompt("Sample article")

    assert "Positive" in prompt
    assert "Negative" in prompt
    assert "Neutral" in prompt


def test_prompt_contains_entity_instruction():

    prompt = generate_prompt("Sample article")

    assert "people" in prompt
    assert "organizations" in prompt
    assert "locations" in prompt


def test_empty_article():

    prompt = generate_prompt("")

    assert "ARTICLE:" in prompt
    assert "SUMMARY" in prompt
