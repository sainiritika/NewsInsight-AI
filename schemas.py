
from pydantic import BaseModel
from typing import Literal
class Entities(BaseModel):
    people: list[str]
    organizations: list[str]
    locations: list[str]

class ArticleAnalysis(BaseModel):
    summary: str
    category: Literal["Politics", "Sports", "Technology", "Business"]
    sentiment: Literal["Positive", "Negative", "Neutral"]
    entities: Entities