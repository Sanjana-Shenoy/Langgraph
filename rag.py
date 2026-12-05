
import os

from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

MODEL = "openai/gpt-oss-120b"


# STAGE 2: Split document into chunks
def split_into_chunks(text, chunk_size=30, overlap=5):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start += chunk_size - overlap

    return chunks


# STAGE 3: Retrieve relevant chunks
def retrieve_chunks(query, chunks, top_k=2):
    if not chunks:
        return []

    vectorizer = TfidfVectorizer()
    chunk_vectors = vectorizer.fit_transform(chunks)

    query_vector = vectorizer.transform([query])

    similarity_scores = cosine_similarity(
        query_vector,
        chunk_vectors
    )[0]

    ranked_indexes = similarity_scores.argsort()[::-1]

    results = []

    for index in ranked_indexes[:top_k]:
        if similarity_scores[index] > 0:
            results.append({
                "chunk": chunks[index],
                "score": float(similarity_scores[index])
            })

    return results


# STAGE 4: Generate an answer using Groq
def generate_answer(query, retrieved_chunks):
    if not retrieved_chunks:
        return "I couldn't find relevant information in your document."

    context = "\n\n".join(
        result["chunk"] for result in retrieved_chunks
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Check your .env file.")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """
                You are AskMyNotes, a helpful document assistant.

                Answer using ONLY the information in the context.

                If the answer is not present in the context,
                say that the information is not available
                in the uploaded document.

                Do not make up information.
                """
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {query}
                """
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# Complete RAG pipeline
def ask_question(document_text, query):
    chunks = split_into_chunks(document_text)

    retrieved_chunks = retrieve_chunks(query, chunks)

    answer = generate_answer(query, retrieved_chunks)

    return answer, retrieved_chunks
