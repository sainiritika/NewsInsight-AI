
def generate_prompt(article: str) -> str:
    return f"""
You are an expert news analysis assistant.

Analyze the following news article.

ARTICLE:
{article}

Perform these tasks:

1. SUMMARY:
Write a concise summary in 3-4 sentences.

2. CATEGORY:
Choose exactly one:
Politics, Sports, Technology, Business.

3. SENTIMENT:
Choose exactly one:
Positive, Negative, Neutral.

4. NAMED ENTITIES:
Extract people, organizations and locations.

Rules:
- Analyze only the information in the article.
- Do not invent facts or entities.
- Return empty lists when entities are not found.
- Keep the response clear and concise.
"""
