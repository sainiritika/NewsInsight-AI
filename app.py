
import streamlit as st

from prompts import generate_prompt
from llm_service import generate_response, generate_answer
from rag_service import (
    create_chunk_embeddings,
    retrieve_relevant_chunks,
    build_rag_prompt
)


# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="NewsInsight AI",
    page_icon="📰",
    layout="wide"
)


# ----------------------------------
# 2. SESSION STATE INITIALIZATION
# ----------------------------------

defaults = {
    "articles": [],
    "chunk_data": [],
    "analysis_results": {},
    "total_tokens": 0,
    "file_uploader_key": 0,
    "article_title": "",
    "article_content": "",
    "article_status": None,
    "ask_result": None,
    "question_key": 0,
    "question_status": None,"input_tokens": 0,
"output_tokens": 0,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ----------------------------------
# 3. HELPER FUNCTIONS
# ----------------------------------

def update_token_usage(usage):

    if usage:
        input_count = getattr(usage, "prompt_tokens", 0) or 0
        output_count = getattr(usage, "completion_tokens", 0) or 0

        st.session_state.input_tokens += input_count
        st.session_state.output_tokens += output_count

        st.session_state.total_tokens += (
            input_count + output_count
        )

# ----------------------------------
# ADD ARTICLE CALLBACK
# ----------------------------------

def add_article():

    title = st.session_state.article_title.strip()
    content = st.session_state.article_content.strip()

    file_key = (
        f"article_file_{st.session_state.file_uploader_key}"
    )

    uploaded_file = st.session_state.get(file_key)

    if uploaded_file is not None:

        content = uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        ).strip()

        if not title:
            title = uploaded_file.name.rsplit(".", 1)[0]

    if not title or not content:

        st.session_state.article_status = (
            "error",
            "Please provide both article title and content."
        )

        return

    article_id = max(
        [article["id"] for article in st.session_state.articles],
        default=0
    ) + 1

    article = {
        "id": article_id,
        "title": title,
        "content": content
    }

    try:

        with st.spinner("Generating article embeddings..."):

            new_chunks = create_chunk_embeddings([article])

            st.session_state.articles.append(article)
            st.session_state.chunk_data.extend(new_chunks)

        st.session_state.article_status = (
            "success",
            "Article added and indexed successfully!"
        )

        # Reset article inputs
        st.session_state.article_title = ""
        st.session_state.article_content = ""
        st.session_state.file_uploader_key += 1

    except Exception as e:

        st.session_state.article_status = (
            "error",
            f"Error while adding article: {e}"
        )


# ----------------------------------
# ASK AI CALLBACK
# ----------------------------------

def ask_ai():

    question = st.session_state.get(
        f"question_input_{st.session_state.question_key}",
        ""
    ).strip()

    if not question:

        st.session_state.question_status = (
            "error",
            "Please enter a question."
        )

        return

    if not st.session_state.chunk_data:

        st.session_state.question_status = (
            "error",
            "Please add articles before asking questions."
        )

        return

    try:

        with st.spinner("Searching articles and generating answer..."):

            retrieved_chunks = retrieve_relevant_chunks(
                question,
                st.session_state.chunk_data,
                top_k=5
            )

            if not retrieved_chunks:

                answer = (
                    "Information not available in the provided articles."
                )

                sources = []

            else:

                prompt = build_rag_prompt(
                    question,
                    retrieved_chunks
                )

                answer, usage = generate_answer(prompt)

                update_token_usage(usage)

                sources = retrieved_chunks

            # Save result before clearing question
            st.session_state.ask_result = {
                "question": question,
                "answer": answer,
                "sources": sources
            }

            st.session_state.question_status = None

            # Change key to reset question input
            st.session_state.question_key += 1

    except Exception as e:

        st.session_state.question_status = (
            "error",
            f"Error while generating answer: {e}"
        )


# ----------------------------------
# 4. HEADER
# ----------------------------------

st.title("📰 NewsInsight AI")

st.caption(
    "Your AI-powered News Analysis and Research Assistant"
)

st.divider()


# ----------------------------------
# 5. ADD ARTICLE
# ----------------------------------

st.subheader("📄 Add Your News Article")

st.text_input(
    "Article Title",
    placeholder="Enter article title...",
    key="article_title"
)

st.text_area(
    "Article Content",
    placeholder="Paste your news article here...",
    height=150,
    key="article_content"
)

st.file_uploader(
    "Or upload a TXT file",
    type=["txt"],
    key=f"article_file_{st.session_state.file_uploader_key}"
)

st.button(
    "Add Article",
    type="primary",
    on_click=add_article
)

if st.session_state.article_status:

    status_type, message = st.session_state.article_status

    if status_type == "success":
        st.success(message)
    else:
        st.error(message)

    st.session_state.article_status = None


# ----------------------------------
# 6. PROJECT METRICS
# ----------------------------------

st.divider()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Articles",
    len(st.session_state.articles)
)

col2.metric(
    "Indexed Chunks",
    len(st.session_state.chunk_data)
)

col3.metric(
    "Input Tokens",
    st.session_state.input_tokens
)

col4.metric(
    "Output Tokens",
    st.session_state.output_tokens
)

col5.metric(
    "Total Tokens Used",
    st.session_state.total_tokens
)
st.divider()


# ----------------------------------
# 7. NEWS ANALYSIS
# ----------------------------------

st.subheader("🤖 AI News Analysis")

if not st.session_state.articles:

    st.info("Add an article first to start AI analysis.")

else:

    selected_article = st.selectbox(
        "Select an article",
        st.session_state.articles,
        format_func=lambda article: article["title"],
        key="selected_article"
    )

    if st.button("Analyze Article", type="primary"):

        try:

            prompt = generate_prompt(
                selected_article["content"]
            )

            with st.spinner("AI is analyzing your article..."):

                analysis, usage = generate_response(prompt)

                st.session_state.analysis_results[
                    selected_article["id"]
                ] = analysis

                update_token_usage(usage)

        except Exception as e:

            st.error(f"Analysis error: {e}")

    analysis = st.session_state.analysis_results.get(
        selected_article["id"]
    )

    if analysis:

        st.markdown("### Summary")
        st.write(analysis.summary)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Category**")
            st.info(analysis.category)

        with col2:
            st.markdown("**Sentiment**")
            st.info(analysis.sentiment)

        st.markdown("### Named Entities")

        col1, col2, col3 = st.columns(3)

      
        col1.write("**People**")
        col1.write(", ".join(analysis.entities.people) or "None found")

        col2.write("**Organizations**")
        col2.write(", ".join(analysis.entities.organizations) or "None found")

        col3.write("**Locations**")
        col3.write(", ".join(analysis.entities.locations) or "None found")


st.divider()


# ----------------------------------
# 8. ASK AI - RAG
# ----------------------------------

st.subheader("💬 Ask AI About Your Articles")

st.text_input(
    "Ask a question",
    placeholder="Example: What is the main objective of the article?",
    key=f"question_input_{st.session_state.question_key}"
)

st.button(
    "Ask AI",
    type="primary",
    on_click=ask_ai
)

# Display validation or API errors
if st.session_state.question_status:

    status_type, message = st.session_state.question_status

    if status_type == "error":
        st.warning(message)

# Display previous answer and sources
# Display answer and sources
if st.session_state.ask_result is not None:

    result = st.session_state.ask_result

    # Display user's question
    st.markdown("### ❓ Your Question")

    st.info(result["question"])

    # Display AI answer
    st.markdown("### 🤖 AI Answer")

    st.write(result["answer"])

    # Display sources
    if result["sources"]:

        st.markdown("### 📚 Sources")

        for chunk in result["sources"]:

            with st.expander(
                f"{chunk['article_title']} — Chunk {chunk['chunk_id']}"
            ):

                st.write(chunk["text"])

                st.caption(
                    f"Similarity Score: {chunk['score']:.3f}"
                )
st.divider()


# ----------------------------------
# 9. YOUR ARTICLES
# ----------------------------------

st.subheader("📚 Your Articles")

if not st.session_state.articles:

    st.caption("No articles added yet.")

else:

    for article in st.session_state.articles:

        st.write(f"📄 {article['title']}")


st.divider()


# ----------------------------------
# 10. CLEAR ALL DATA
# ----------------------------------

if st.button("Clear All Data"):

    st.session_state.articles = []
    st.session_state.chunk_data = []
    st.session_state.analysis_results = {}
    st.session_state.total_tokens = 0

    st.session_state.ask_result = None
    st.session_state.question_status = None
    st.session_state.article_status = None

    st.session_state.article_title = ""
    st.session_state.article_content = ""

    st.session_state.file_uploader_key += 1
    st.session_state.question_key += 1
    st.session_state.input_tokens = 0
    st.session_state.output_tokens = 0

    st.rerun()
