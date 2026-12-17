from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def generate_embeddings(text: str):
    """
    Generates an embedding for the given text using the specified model.
    """
    embedding = model.encode(text)
    return embedding

def calculate_similarity(article1:str,article2:str)->float:
    """
    Calculates the cosine similarity between two articles based on their embeddings.
    """
    embedding1 = generate_embeddings(article1)
    embedding2 = generate_embeddings(article2)
    similarity = cosine_similarity([embedding1], [embedding2])[0][0]
    return float(similarity)