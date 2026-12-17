from rag_service import split_into_chunks,create_chunk_embedding
'''
chunks=split_into_chunks('A'*1400)
print("Total Chunks:",len(chunks))
print("Chunk lengths :: ",[len(c) for c in chunks])


chunks=split_into_chunks('OpneAI announced a new AI safety research initiative.'*20)
data=create_chunk_embedding(chunks)
print("Chunks :: ",len(data))
print("First chunk id :: ",data[0]['chunk_id'])
print("Chunk Text :: ",data[0]['text'])
print("Chunk Embedding :: ",data[0]['embedding'].shape)



from data.sample_articles import sample_articles

from rag_service import (
    split_into_chunks,
    create_chunk_embedding,
    retrieve_relevant_chunks,
    build_rag_prompt
)

from llm_service import generate_answer

# Select an article
article = sample_articles[0]

# 1. Chunking
chunks = split_into_chunks(
    article["content"],
    chunk_size=200,
    overlap=40
)

# 2. Generate embeddings
chunk_data = create_chunk_embedding(chunks)

# 3. User question
question = "What is the purpose of the AI safety initiative?"

# 4. Retrieve relevant chunks
retrieved_chunks = retrieve_relevant_chunks(
    question,
    chunk_data,
    top_k=2
)

# 5. Build RAG prompt
prompt = build_rag_prompt(
    question,
    retrieved_chunks
)

# 6. Generate answer
answer, usage = generate_answer(prompt)

print("\nQUESTION:", question)

print("\nANSWER:")
print(answer)

print("\nSOURCES:")
for chunk in retrieved_chunks:
    print(
        f"Article chunk {chunk['chunk_id']} "
        f"(similarity: {chunk['score']:.4f})"
    )

print("\nTOKEN USAGE:")
print("Input:", usage.prompt_tokens)
print("Output:", usage.completion_tokens)
print("Total:", usage.total_tokens)
'''
