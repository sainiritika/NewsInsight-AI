
from embedding_service import generate_embeddings
from sklearn.metrics.pairwise import cosine_similarity


def split_into_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)

    return chunks


def create_chunk_embeddings(
    articles: list[dict],
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:

    chunk_data = []

    for article in articles:

        chunks = split_into_chunks(
            article["content"],
            chunk_size,
            overlap
        )

        for index, chunk in enumerate(chunks):

            embedding = generate_embeddings(chunk)

            chunk_data.append({
                "article_id": article["id"],
                "article_title": article["title"],
                "chunk_id": index + 1,
                "text": chunk,
                "embedding": embedding
            })

    return chunk_data


def retrieve_relevant_chunks(
    question: str,
    chunk_data: list[dict],
    top_k: int = 5,
    min_score: float = 0.20
) -> list[dict]:

    if not question or not question.strip():
        return []

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    if not chunk_data:
        return []

    question_embedding = generate_embeddings(question)

    embeddings = [
        item["embedding"] for item in chunk_data
    ]

    scores = cosine_similarity(
        [question_embedding],
        embeddings
    )[0]

    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indexes[:top_k]:

        score = float(scores[index])

        if score < min_score:
            continue

        item = chunk_data[index]

        results.append({
            "article_id": item["article_id"],
            "article_title": item["article_title"],
            "chunk_id": item["chunk_id"],
            "text": item["text"],
            "score": score
        })

    return results


def build_rag_prompt(
    question: str,
    retrieved_chunks: list[dict]
) -> str:

    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"""
Article Title: {chunk['article_title']}
Chunk Content:
{chunk['text']}
"""
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a helpful news research assistant.

You have been provided with information from multiple news articles.

IMPORTANT RULES:
1. Read all the provided article content carefully.
2. Answer the user's question using the provided content only.
3. You can combine information from different articles.
4. Do not ignore relevant information from any article.
5. Do not make up facts.
6. If the information is genuinely missing, say:
Information not available in the provided articles.

ARTICLE CONTEXT:
{context}

USER QUESTION:
{question}

Write a clear and informative answer.
Mention the company names wherever relevant.
"""

    return prompt
