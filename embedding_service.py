from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

'''To prevent unnecessary model loading during CI.
Model will be loaded when actual embedding geenration needs to be done.in CI unit test we are mocking embedding
functionso that real model is not loaded.'''

_model=None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def generate_embeddings(text: str):
    """
    Generates an embedding for the given text using the specified model.
    """
    
    if not text or not text.strip():
        
        return []
    model=get_model()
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