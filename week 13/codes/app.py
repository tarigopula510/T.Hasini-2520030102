
import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

st.set_page_config(
    page_title="Week 13 - Embeddings Lab",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Week 13: Embeddings Lab")
st.subheader("TF-IDF vs BM25 vs Sentence Transformers")

documents = [
    "Machine learning is a branch of artificial intelligence that enables computers to learn from data.",
    "Deep learning uses neural networks with multiple layers to process complex information.",
    "Natural language processing helps computers understand and generate human language.",
    "Python is a popular programming language used for artificial intelligence and data science.",
    "Supervised learning trains models using labeled datasets.",
    "Unsupervised learning discovers hidden patterns in unlabeled data.",
    "Computer networks connect devices and allow them to exchange information.",
    "Cloud computing provides computing services such as storage and servers over the internet.",
    "Database management systems store, organize, and retrieve structured information.",
    "Transformers use attention mechanisms to understand relationships between words."
]

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def create_search_models():
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    tokenized_docs = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)

    model = load_model()
    embeddings = model.encode(documents, normalize_embeddings=True)

    return vectorizer, tfidf_matrix, bm25, model, embeddings

with st.spinner("Loading search models..."):
    vectorizer, tfidf_matrix, bm25, model, embeddings = create_search_models()

query = st.text_input(
    "Enter your course-material question:",
    placeholder="Example: How do computers learn from data?"
)

top_k = st.slider("Number of results", 1, 5, 3)

def search_tfidf(query):
    query_vector = vectorizer.transform([query])
    scores = (tfidf_matrix @ query_vector.T).toarray().flatten()
    return np.argsort(scores)[::-1][:top_k], scores

def search_bm25(query):
    scores = bm25.get_scores(query.lower().split())
    return np.argsort(scores)[::-1][:top_k], scores

def search_embeddings(query):
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0]
    scores = embeddings @ query_embedding
    return np.argsort(scores)[::-1][:top_k], scores

if query:
    st.markdown("---")

    methods = [
        ("TF-IDF", search_tfidf),
        ("BM25", search_bm25),
        ("Sentence Transformers", search_embeddings)
    ]

    results = {}

    for name, search_function in methods:
        indices, scores = search_function(query)
        results[name] = (indices, scores)

    col1, col2, col3 = st.columns(3)

    for col, (name, search_function) in zip(
        [col1, col2, col3], methods
    ):
        with col:
            st.subheader(name)

            indices, scores = results[name]

            for rank, index in enumerate(indices):
                st.markdown(f"**Rank {rank + 1}**")
                st.write(documents[index])
                st.caption(f"Score: {scores[index]:.4f}")
                st.markdown("---")

    st.subheader("📊 Comparison")

    st.write("""
    - **TF-IDF:** Uses word frequency and inverse document frequency.
    - **BM25:** Uses keyword matching with document-length normalization.
    - **Sentence Transformers:** Uses semantic similarity to understand query meaning.
    """)

else:
    st.info("Enter a question above to compare all three search methods.")

st.markdown("---")
st.caption("Week 13 | Generative AI Lab")
