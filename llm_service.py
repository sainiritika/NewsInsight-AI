
import os
from dotenv import load_dotenv
from groq import Groq

from schemas import ArticleAnalysis

load_dotenv()


_client = None

MODEL_NAME = "openai/gpt-oss-20b"
'''Lazy Intitialization of Groq client. when pytest will be imported the groq api key will not
be required'''
def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY","").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        _client = Groq(api_key=api_key)
    return _client

def generate_response(prompt: str):
    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a professional news analysis assistant."
            },
            {"role": "user", "content": prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "news_analysis",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "category": {
                            "type": "string",
                            "enum": [
                                "Politics", "Sports",
                                "Technology", "Business"
                            ]
                        },
                        "sentiment": {
                            "type": "string",
                            "enum": [
                                "Positive", "Negative", "Neutral"
                            ]
                        },
                        "entities": {
                            "type": "object",
                            "properties": {
                                "people": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                },
                                "organizations": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                },
                                "locations": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                }
                            },
                            "required": [
                                "people",
                                "organizations",
                                "locations"
                            ],
                            "additionalProperties": False
                        }
                    },
                    "required": [
                        "summary", "category",
                        "sentiment", "entities"
                    ],
                    "additionalProperties": False
                }
            }
        },
        temperature=0.1,
        max_completion_tokens=1000
    )

    content = response.choices[0].message.content

    analysis = ArticleAnalysis.model_validate_json(content)

    return analysis, response.usage


def generate_answer(prompt: str):
    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a news research assistant. "
                    "Answer using the supplied context only."
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.1,
        max_completion_tokens=600
    )

    answer = response.choices[0].message.content

    return answer, response.usage
