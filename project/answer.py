
# ============================================================
# Imports
# ============================================================
import os
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from litellm import completion
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# Configuration
# ============================================================

# Load environment variables from .env, overriding any already set in the shell
load_dotenv(override=True)


embeddings_model = HuggingFaceEmbeddings(model_name="nomic-ai/nomic-embed-text-v1.5")
# Auto-discover the persisted Chroma vector store (the folder containing chroma.sqlite3) next to this file
db_name = str(next(Path(__file__).parent.glob("*/chroma.sqlite3")).parent)
# LLM used for query rewriting, reranking and the final answer
MODEL = "ollama_chat/qwen3:8b"
# Number of chunks to retrieve for each search query
RETRIEVAL_K = 20
# Number of chunks passed to the LLM as context after reranking
FINAL_K = 10


# ============================================================
# Data models
# ============================================================

class RankOrder(BaseModel):
    # Structured reply format for the reranker: chunk IDs, most relevant first
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


# ============================================================
# Reranking
# ============================================================

# Ask the LLM to sort the chunks from most to least relevant
def rerank(question, chunks):
    # System prompt: defines the LLM's role and the exact output it must return
    system_prompt = """
        You are a document re-ranker.
        You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
        The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
        You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
        Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
        """
    # User prompt: the question, followed by the numbered chunks to sort
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    # Label each chunk with a 1-based ID so the LLM can refer to it
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    # Build the chat messages (system instructions + user question and chunks)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    # Call the LLM, requesting a reply that matches the RankOrder schema
    response = completion(model=MODEL, messages=messages, response_format=RankOrder, api_base="http://localhost:11434", reasoning_effort="medium")
    # Extract the text of the LLM's reply
    reply = response.choices[0].message.content
    # Parse the JSON reply into a list of chunk IDs
    order = RankOrder.model_validate_json(reply).order
    # Print the new order for debugging
    print(order)
    # Return the chunks in the new order, converting 1-based IDs to 0-based list indexes
    return [chunks[i - 1] for i in order]


# ============================================================
# Retrieval
# ============================================================

# Find the chunks closest in meaning to the question (not yet reranked)
def fetch_context_unranked(question):
    # Open the persisted Chroma vector database
    vectorstore = Chroma(persist_directory=db_name, embedding_function=embeddings_model)
    # Configure a retriever that returns the top RETRIEVAL_K matches
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    # Run the similarity search
    results = retriever.invoke(question)
    # Return the matching chunks
    return results

# Combine two chunk lists, keeping the first list in full and adding only
# the chunks from the second list whose text is not already present
def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = [chunk.page_content for chunk in chunks]
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


# ============================================================
# Prompt construction
# ============================================================

# System prompt for the final answer. {context} is replaced with the retrieved chunks
SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""

# Build the message list for the final answer, including each chunk's source file in the context
def make_rag_messages(question, history, chunks):
    # Format each chunk as "Extract from <source>:" followed by its text, separated by blank lines
    context = "\n\n".join(f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks)
    # Insert the formatted context into the system prompt
    system_prompt = SYSTEM_PROMPT.format(context=context)
    # Final order: system prompt, prior conversation turns, then the new question
    return [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": question}]


# ============================================================
# Query rewriting
# ============================================================

def rewrite_query(question, history=[]):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    # Prompt asking the LLM to turn the user's question into a short, focused search query
    message = f"""
        You are in a conversation with a user, answering questions about the company Insurellm.
        You are about to look up information in a Knowledge Base to answer the user's question.

        This is the history of your conversation so far with the user:
        {history}

        And this is the user's current question:
        {question}

        Respond only with a single, refined question that you will use to search the Knowledge Base.
        It should be a VERY short specific question most likely to surface content. Focus on the question details.
        Don't mention the company name unless it's a general question about the company.
        IMPORTANT: Respond ONLY with the knowledgebase query, nothing else.
        """
    # Send the prompt as a user message, since Anthropic models require one (no separate system message here)
    response = completion(model=MODEL,api_base="http://localhost:11434",messages=[{"role": "user", "content": message}], reasoning_effort="medium")
    # Return the rewritten search query
    return response.choices[0].message.content


# ============================================================
# Retrieval pipeline
# ============================================================

# Full retrieval step: searches with both the original and rewritten question, then reranks
def fetch_context(original_question, history=None):
    # Rewrite the question into a search-friendly form
    rewritten_question = rewrite_query(original_question, history)
    print(rewritten_question)
    # Search with both the original and rewritten question (query expansion).
    # The same approach can be extended to more query variants. (by asking LLM to generate more user query variants)
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    # Combine the two result sets, dropping duplicates
    chunks = merge_chunks(chunks1, chunks2)
    # Rerank the combined chunks against the original question
    reranked = rerank(original_question, chunks)
    # Keep only the top FINAL_K chunks
    return reranked[:FINAL_K]


# ============================================================
# Main entry point
# ============================================================

def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context
    """
    # Step 1: Retrieve, rewrite and rerank the matching chunks
    chunks = fetch_context(question, history)
    # Step 2: Build the prompt from the question, history and chunks
    messages = make_rag_messages(question, history, chunks)
    # Step 3: Ask the LLM for the final answer
    response = completion(model=MODEL, api_base="http://localhost:11434", messages=messages, reasoning_effort="medium")
    # Return the answer text along with the chunks it was based on
    return response.choices[0].message.content, chunks

