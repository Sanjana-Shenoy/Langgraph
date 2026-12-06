
import os

from dotenv import load_dotenv
from groq import Groq
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# Define shared state for LangGraph
class RAGState(TypedDict):
    query: str
    vector_store: Any
    retrieved_chunks: list
    answer: str
load_dotenv()

MODEL = "openai/gpt-oss-120b"

# Initialize embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)


# STEP 1: Split document using LangChain
def split_document(text):

    document = Document(
        page_content=text,
        metadata={"source": "uploaded_document"}
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents([document])

    return chunks


# STEP 2: Create FAISS vector database
def create_vector_store(text):

    chunks = split_document(text)

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    return vector_store


# STEP 3: Retrieve using LangChain retriever
def retrieve_chunks(vector_store, query, top_k=2):

    retriever = vector_store.as_retriever(
        search_kwargs={"k": top_k}
    )

    retrieved_documents = retriever.invoke(query)

    results = []

    for document in retrieved_documents:

        results.append({
            "chunk": document.page_content
        })

    return results


# STEP 4: Generate answer using Groq
def generate_answer(query, retrieved_chunks):

    if not retrieved_chunks:
        return "I couldn't find relevant information in your document."

    context = "\n\n".join(
        result["chunk"] for result in retrieved_chunks
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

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


# COMPLETE RAG PIPELINE

# LANGGRAPH NODE 1: Retrieve relevant documents
def retrieve_node(state: RAGState):

    print("Executing retrieval node...")

    retrieved_chunks = retrieve_chunks(
        state["vector_store"],
        state["query"]
    )

    return {
        "retrieved_chunks": retrieved_chunks
    }


# LANGGRAPH NODE 2: Generate answer
def generate_node(state: RAGState):

    print("Executing answer generation node...")

    answer = generate_answer(
        state["query"],
        state["retrieved_chunks"]
    )

    return {
        "answer": answer
    }


# BUILD LANGGRAPH WORKFLOW

builder = StateGraph(RAGState)

# Register nodes
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

# Define execution order
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

# Compile the graph
rag_graph = builder.compile()


# RUN COMPLETE RAG WORKFLOW
def ask_question(vector_store, query):

    initial_state = {
        "query": query,
        "vector_store": vector_store,
        "retrieved_chunks": [],
        "answer": ""
    }

    result = rag_graph.invoke(initial_state)

    return result["answer"], result["retrieved_chunks"]

