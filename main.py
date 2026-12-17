''' ONLY MADE FOR TESTING PURPOSES. DO NOT USE IN PRODUCTION. '''

import logging
from prompts import generate_prompt
from llm_service import generate_response
from embedding_service import generate_embeddings,calculate_similarity


def main():
    article="""
   OpenAI announced a new artificial intelligence research
    initiative in San Francisco on Monday.

    The company said the initiative aims to improve AI safety
    and make advanced AI systems more useful for businesses
    and researchers.
    """
    article0="""OpenAI announced a new artificial intelligence research initiativeto improve AI safety ."""
    article1="""The company annunced a new AI safety research program to develop sfaer artificial intelligence systems"""
    article2=""""India defated Austrailia in an exciting cricket match.The team won the final match of the articles"""
    score12=calculate_similarity(article0,article1)
    score13=calculate_similarity(article1,article2)
    print("\n SIMILARITY RESULTS")
    print("-" * 50)

    print("Article 0  vs Article 1 Similarity Score:", round(score12,4))
    print("Article 1 vs Article 2 Similarity Score:", round(score13,4))
    if score12>0.63:
        print("Article  and Article 1 are likely similar")
    else:
        print("Article  and Article 1 are less similar")

    if score13>0.63:
        print("Article 1 and Article 2 are likely similar")
    else:
        print("Article 1 and Article 2 are less similar")
    embedding=generate_embeddings(article)
    print("\n Embedding :: ",embedding)
    print("\n Embeddig dimensions :: ",embedding.shape)
    print("\n Number of dimensions :: ",len(embedding))
    prompt=generate_prompt(article)
    print("Analyzing article...\n")
    
    response, usage= generate_response(prompt)
    print("News Analysis")
    print("-" * 50)
    print(response.model_dump_json(indent=2))  # Print the response in JSON format with indentation
    print("\nToken Usage")
    print("-" * 50)
    print("Input Tokens:", usage.prompt_tokens)
    print("Output Tokens:", usage.completion_tokens)
    print("Total Tokens:", usage.total_tokens)
if __name__ == "__main__":
    main()
