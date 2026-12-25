import streamlit as st
import hashlib
import logging
from time import perf_counter
from google.genai import errors
from embeddings import load_model
from retrieval import retrieve_chunks
from llm import load_llm, generate_response, MODEL_NAME
from prompt_builder import build_prompt
from document_processor import process_document

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DocuReader",
    page_icon="📃",
    layout="wide",
    initial_sidebar_state="expanded"
)

logger = logging.getLogger(__name__)

# ==================================================
# 2. RESOURCE CACHING
# ==================================================

@st.cache_resource
def get_embedding_model():
    return load_model()


@st.cache_resource
def get_llm_client():
    return load_llm()


# ==================================================
# 3. SESSION STATE
# ==================================================

defaults = {
    "document_hash": None,
    "document": None,
    "processing_time": None,
    "answer": None,
    "results": [],
    "last_question": None,
    "generation_error": None,
    "retrieval_time": None,
    "generation_time": None,
    "total_response_time": None,
    "last_top_k": None,
    "last_min_score": None
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


def reset_answer():

    st.session_state.answer = None
    st.session_state.results = []
    st.session_state.last_question = None
    st.session_state.generation_error = None
    st.session_state.retrieval_time = None
    st.session_state.generation_time = None
    st.session_state.total_response_time = None
    st.session_state.last_top_k = None
    st.session_state.last_min_score = None


def reset_document():

    st.session_state.document_hash = None
    st.session_state.document = None
    st.session_state.processing_time = None

    reset_answer()


# ==================================================
# 4. API ERROR HANDLING
# ==================================================

def get_api_error_message(error):

    if error.code == 429:

        return (
            "API rate limit or quota exceeded. "
            "Please try again later or check your quota."
        )

    elif error.code in (500, 502, 503, 504):

        return (
            "The AI service is temporarily unavailable. "
            "Please try again in a few moments."
        )

    elif error.code in (401, 403):

        return (
            "API authentication or permission error. "
            "Please check the API configuration."
        )

    elif error.code == 404:

        return (
            "The selected AI model is unavailable "
            "or could not be found."
        )

    elif error.code == 400:

        return (
            "The AI service received an invalid request."
        )

    else:

        return (
            f"An API error occurred (Code: {error.code}). "
            "Please try again later."
        )


# ==================================================
# 5. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("📃DocuReader")

    st.caption(
        "AI document exploration"
    )

    st.divider()

    st.header("Your Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help=(
            "Upload a text-based PDF document. "
            "Scanned documents may require OCR."
        )
    )

    st.divider()

    st.header("Retrieval Settings")

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=3,
        help=(
            "Maximum number of relevant document chunks "
            "provided to the language model."
        )
    )

    min_score = st.slider(
        "Minimum similarity score",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help=(
            "Minimum cosine similarity required for a chunk "
            "to be retrieved. Higher values apply stricter "
            "relevance filtering."
        )
    )

    st.caption(
        "Similarity scores measure semantic relevance, "
        "not answer confidence."
    )

    st.divider()

    with st.expander("Technology Stack"):

        st.markdown(
            """
            - **Embeddings:** all-MiniLM-L6-v2
            - **Vector search:** FAISS
            - **Language model:** Google Gemini
            - **PDF extraction:** pypdf
            - **Frontend:** Streamlit
            """
        )

        st.caption(f"Gemini model: {MODEL_NAME}")

    with st.expander("Privacy & Limitations"):

        st.write(
            "Document extraction, embedding generation and "
            "vector search run on the application host."
        )

        st.write(
            "Your question and retrieved document excerpts "
            "are sent to Google's Gemini API for answer "
            "generation."
        )

        st.write(
            "Do not upload confidential or sensitive "
            "documents unless you are authorized to do so."
        )

        st.write(
            "AI-generated answers may contain errors. "
            "Always verify important information against "
            "the original document."
        )

    st.divider()

    st.caption("Developed by Aliya Parvez Shaikh")


# ==================================================
# 6. MAIN APPLICATION HEADER
# ==================================================

st.title("DocuReader")

st.markdown(
    "### Your document, understood."
)

st.write(
    "Ask questions, discover insights and explore "
    "your PDF with context-grounded AI answers "
    "and page-level citations."
)

st.divider()


# ==================================================
# 7. EMPTY DOCUMENT STATE
# ==================================================

if uploaded_file is None:

    reset_document()

    st.info(
        "Upload a PDF using the sidebar to get started."
    )

    st.subheader("How DocuReader Works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("#### 1. Upload")

        st.write(
            "Upload a PDF. DocuReader extracts and "
            "organizes its readable text."
        )

    with col2:

        st.markdown("#### 2. Ask")

        st.write(
            "Enter a question. Semantic search identifies "
            "the most relevant document excerpts."
        )

    with col3:

        st.markdown("#### 3. Discover")

        st.write(
            "Receive an AI-generated answer with "
            "page references and supporting sources."
        )

    st.stop()


# ==================================================
# 8. DOCUMENT PROCESSING
# ==================================================

pdf_bytes = uploaded_file.getvalue()

document_hash = hashlib.sha256(
    pdf_bytes
).hexdigest()

document_changed = (
    st.session_state.document_hash != document_hash
    or st.session_state.document is None
)

if document_changed:

    reset_document()

    try:

        with st.spinner(
            "Reading and indexing your document..."
        ):

            model = get_embedding_model()

            start_time = perf_counter()

            document = process_document(
                pdf_bytes,
                model
            )

            processing_time = (
                perf_counter() - start_time
            )

            st.session_state.document = document

            st.session_state.document_hash = (
                document_hash
            )

            st.session_state.processing_time = (
                processing_time
            )

    except Exception as e:

        logger.error(
            "Document processing failed: %s",
            type(e).__name__
        )

        st.error(
            "Unable to process the uploaded PDF. "
            "Please check that the file is valid "
            "and readable."
        )

        st.stop()


# Retrieve processed document

document = st.session_state.document

pages = document["pages"]
full_text = document["full_text"]
chunks = document["chunks"]
embeddings = document["embeddings"]
index = document["index"]

readable_page_count = document.get(
    "readable_page_count",
    sum(bool(page["text"].strip()) for page in pages)
)


# ==================================================
# 9. DOCUMENT STATUS
# ==================================================

if not chunks:

    st.warning(
        "The PDF was opened, but no searchable text "
        "could be extracted. It may contain scanned "
        "images or image-based pages. OCR is not "
        "currently supported."
    )

elif document_changed:

    st.success(
        "Document processed successfully. "
        "You can now ask questions."
    )

else:

    st.success(
        "Document ready. "
        "Reusing stored embeddings and index."
    )


# ==================================================
# 10. DOCUMENT OVERVIEW
# ==================================================

st.subheader("Document Overview")

st.caption(f"File: {uploaded_file.name}")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Pages",
    document["page_count"]
)

col2.metric(
    "Readable Pages",
    readable_page_count
)

col3.metric(
    "Words",
    f"{document['word_count']:,}"
)

col4.metric(
    "Text Chunks",
    len(chunks)
)

st.caption(
    f"Initial processing time: "
    f"{st.session_state.processing_time:.4f} seconds"
)

if (
    readable_page_count < document["page_count"]
    and chunks
):

    st.warning(
        "Some pages contain no extractable text. "
        "Answers may not cover the entire PDF."
    )

if not chunks:

    st.stop()

st.divider()


# ==================================================
# 11. QUESTION INPUT
# ==================================================

st.subheader("Ask Your Document")

st.caption(
    "Ask a question about the uploaded PDF. "
    "Answers are generated using retrieved "
    "document context."
)

with st.form("question_form"):

    question = st.text_area(
        "Your question",
        placeholder=(
            "e.g. What are the main findings "
            "of this document?"
        ),
        height=100,
        key=f"question_{document_hash}"
    )

    submitted = st.form_submit_button(
        "Generate Answer",
        type="primary",
        use_container_width=True
    )


# ==================================================
# 12. RETRIEVAL AND GENERATION
# ==================================================

if submitted:

    reset_answer()

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        st.session_state.last_question = question.strip()
        st.session_state.last_top_k = top_k
        st.session_state.last_min_score = min_score

        total_start = perf_counter()

        try:

            model = get_embedding_model()

            # Semantic retrieval

            with st.spinner(
                "Searching for relevant information..."
            ):

                retrieval_start = perf_counter()

                results = retrieve_chunks(
                    question,
                    model,
                    index,
                    chunks,
                    top_k=top_k,
                    min_score=min_score
                )

                st.session_state.retrieval_time = (
                    perf_counter() - retrieval_start
                )

            st.session_state.results = results

            # Generate answer only if context exists

            if results:

                with st.spinner(
                    "Generating a document-grounded answer..."
                ):

                    generation_start = perf_counter()

                    prompt = build_prompt(
                        question,
                        results
                    )

                    client = get_llm_client()

                    answer = generate_response(
                        prompt,
                        client
                    )

                    st.session_state.generation_time = (
                        perf_counter() - generation_start
                    )

                if answer.strip():

                    st.session_state.answer = answer

                else:

                    st.session_state.generation_error = (
                        "The language model returned "
                        "an empty response."
                    )

        except errors.APIError as e:

            st.session_state.generation_error = (
                get_api_error_message(e)
            )

        except Exception as e:

            logger.error(
                "Question processing failed: %s",
                type(e).__name__
            )

            st.session_state.generation_error = (
                "An unexpected error occurred while "
                "processing your question."
            )

        finally:

            st.session_state.total_response_time = (
                perf_counter() - total_start
            )


# ==================================================
# 13. GENERATED ANSWER
# ==================================================

if st.session_state.last_question is not None:

    st.divider()

    st.subheader("✨ Generated Answer")

    st.caption(
        f"Question: {st.session_state.last_question}"
    )

    with st.container(border=True):

        if st.session_state.generation_error:

            st.error(
                st.session_state.generation_error
            )

        elif not st.session_state.results:

            st.warning(
                "No sufficiently relevant information "
                "was found in the uploaded document."
            )

            st.caption(
                "Try rephrasing your question or "
                "adjusting the retrieval settings."
            )

        elif st.session_state.answer:

            st.markdown(
                st.session_state.answer
            )

        st.caption(
            "Verify important information against "
            "the retrieved sources and original PDF."
        )


    # Response performance metrics

    st.markdown("#### Response Performance")

    time_col1, time_col2, time_col3 = st.columns(3)

    retrieval_time = st.session_state.retrieval_time
    generation_time = st.session_state.generation_time
    total_time = st.session_state.total_response_time

    time_col1.metric(
        "Retrieval",
        (
            f"{retrieval_time:.3f} s"
            if retrieval_time is not None
            else "N/A"
        )
    )

    time_col2.metric(
        "Generation",
        (
            f"{generation_time:.3f} s"
            if generation_time is not None
            else "N/A"
        )
    )

    time_col3.metric(
        "Total Response",
        (
            f"{total_time:.3f} s"
            if total_time is not None
            else "N/A"
        )
    )

    st.caption(
        f"Settings used for this response: "
        f"Top-k = {st.session_state.last_top_k} | "
        f"Minimum similarity = "
        f"{st.session_state.last_min_score:.2f}"
    )


    # Download generated answer

    if st.session_state.answer:

        source_summary = "\n".join(
            (
                f"- Page {result['page_number']} "
                f"(Similarity: {result['score']:.4f})"
            )
            for result in st.session_state.results
        )

        download_text = (
            "DocuReader\n"
            "==========\n\n"
            f"Document: {uploaded_file.name}\n\n"
            f"Question: {st.session_state.last_question}\n\n"
            "Generated Answer:\n\n"
            f"{st.session_state.answer}\n\n"
            "Retrieved Sources:\n"
            f"{source_summary}\n\n"
            "AI-generated content. Verify against "
            "the original document."
        )

        st.download_button(
            label="⬇ Download Answer",
            data=download_text,
            file_name="docureader_answer.txt",
            mime="text/plain"
        )


# ==================================================
# 14. RETRIEVED SOURCES
# ==================================================

if st.session_state.results:

    st.divider()

    st.subheader("📚 Retrieved Sources")

    st.caption(
        "These excerpts were retrieved as context "
        "for the language model. Not every retrieved "
        "source is necessarily cited in the answer."
    )

    for rank, result in enumerate(
        st.session_state.results,
        start=1
    ):

        with st.expander(
            f"Source {rank} | "
            f"Page {result['page_number']} | "
            f"Similarity: {result['score']:.4f}",
            expanded=(rank == 1)
        ):

            st.caption(
                f"Chunk ID: {result['chunk_id']}"
            )

            st.progress(
                max(
                    0.0,
                    min(1.0, float(result["score"]))
                )
            )

            st.text(result["text"])


# ==================================================
# 15. TECHNICAL DIAGNOSTICS
# ==================================================

st.divider()

with st.expander("⚙ Technical Diagnostics"):

    st.markdown("#### Document Statistics")

    diag_col1, diag_col2 = st.columns(2)

    diag_col1.metric(
        "Characters",
        f"{document['character_count']:,}"
    )

    diag_col2.metric(
        "Extracted Chunks",
        len(chunks)
    )

    st.markdown("#### Embedding Information")

    emb_col1, emb_col2 = st.columns(2)

    emb_col1.metric(
        "Total Embeddings",
        embeddings.shape[0]
    )

    emb_col2.metric(
        "Embedding Dimensions",
        embeddings.shape[1]
    )

    st.caption("First 20 values of the first embedding:")

    st.code(
        str(embeddings[0][:20].tolist())
    )

    st.markdown("#### FAISS Index Information")

    index_col1, index_col2 = st.columns(2)

    index_col1.metric(
        "Indexed Vectors",
        index.ntotal
    )

    index_col2.metric(
        "Index Dimensions",
        index.d
    )

    st.markdown("#### Chunk Preview")

    for chunk in chunks[:3]:

        st.markdown(
            f"**Chunk {chunk['chunk_id']} — "
            f"Page {chunk['page_number']}**"
        )

        st.caption(
            f"Characters: {len(chunk['text'])}"
        )

        st.text(chunk["text"])

        st.divider()

    st.markdown("#### Extracted Text Preview")

    st.text_area(
        "First 5,000 characters",
        value=full_text[:5000],
        height=300,
        disabled=True,
        key=f"preview_{document_hash}"
    )

    st.markdown("#### Document Identifier")

    st.code(document_hash)

    st.caption(
        "SHA-256 hashing identifies document changes "
        "and enables reuse of processed document data."
    )


# ==================================================
# 16. FOOTER
# ==================================================

st.divider()

st.caption(
    "DocuReader | Retrieval-Augmented Generation (RAG) | "
    "Developed by Aliya Parvez Shaikh"
)
