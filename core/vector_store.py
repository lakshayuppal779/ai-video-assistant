import hashlib
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)  # load the embedding model only once
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def collection_name(transcript: str) -> str:
    """Each transcript gets its own collection, so sessions never mix."""
    return "meeting_" + hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:32]


def load_vector_store(transcript: str) -> Chroma:
    return Chroma(
        collection_name=collection_name(transcript),
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def build_vector_store(transcript: str) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(splitter.split_text(transcript))
    ]

    vector_store = load_vector_store(transcript)
    if len(vector_store.get(include=[])["ids"]) < len(docs):
        print("Building vector store")
        # fixed ids mean a repeat run overwrites chunks instead of duplicating them
        vector_store.add_documents(docs, ids=[f"chunk-{i}" for i in range(len(docs))])
    else:
        print("Reusing saved vector store")
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})