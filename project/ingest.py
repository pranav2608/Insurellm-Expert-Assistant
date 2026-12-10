# ===== Imports: libraries for file handling, progress bar, env vars, chunking, embeddings and Chroma =====
import os
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ===== Configuration: knowledge base location, vector DB folder, embedding model =====
BASE_DIR = Path(__file__).parent
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge-base"
DB_NAME = str(BASE_DIR / "VectorStore_InsureLLM_Data")
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
load_dotenv(override=True)


# ===== Step 1: Load every .md document from the knowledge base =====
def fetch_documents():
    """Return a list of {"type", "source", "text"} dicts for every .md file."""
    documents = []
    # Each top-level folder (e.g. products, employees) is the document type
    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        if not folder.is_dir():
            continue
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": folder.name, "source": file.as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents


# ===== Step 2: Set up the embedding model (turns text into vectors) =====
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


# ===== Step 3: Split documents into semantic chunks =====
def create_chunks(documents, embeddings):
    """Split each document where the topic changes; chunks keep type/source metadata."""
    # Higher threshold amount -> bigger chunks, fewer of them
    chunker = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=85,
    )
    chunks = []
    for doc in tqdm(documents, desc="Creating chunks", unit="doc"):
        metadata = {"type": doc["type"], "source": doc["source"]}
        chunks.extend(chunker.create_documents([doc["text"]], metadatas=[metadata]))
    return chunks


# ===== Step 4: Embed the chunks and store them in the Chroma vector database =====
def create_vectorstore(chunks, embeddings, db_name=DB_NAME):
    """Rebuild the Chroma DB from scratch with the given chunks."""
    # If an old database exists, delete its collection first
    if os.path.exists(db_name):
        Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()

    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)
    print(f"Vectorstore created with {vectorstore._collection.count()} documents")
    return vectorstore


# ===== Step 5: Verify the vector store (count vectors and check dimensions) =====
def verify_vectorstore(vectorstore):
    collection = vectorstore._collection
    count = collection.count()
    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    dimensions = len(sample_embedding)
    print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")
    return count, dimensions


# ===== Run the full ingestion pipeline =====
def main():
    documents = fetch_documents()
    embeddings = get_embeddings()
    chunks = create_chunks(documents, embeddings)
    vectorstore = create_vectorstore(chunks, embeddings)
    verify_vectorstore(vectorstore)


if __name__ == "__main__":
    main()
