
import streamlit as st

from rag import create_vector_store, ask_question

st.set_page_config(
    page_title="AskMyNotes",
    page_icon="📚",
    layout="centered"
)

st.title("📚 AskMyNotes")
st.write("Upload your notes and ask questions about their content.")

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_text" not in st.session_state:
    st.session_state.document_text = ""

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = ""
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Upload document
uploaded_file = st.file_uploader(
    "Upload your notes (.txt)",
    type=["txt"]
)

if uploaded_file is not None:

    document_text = uploaded_file.getvalue().decode("utf-8")

    if (
        uploaded_file.name != st.session_state.uploaded_file_name
        or document_text != st.session_state.document_text
    ):

        st.session_state.document_text = document_text
        st.session_state.uploaded_file_name = uploaded_file.name
        st.session_state.messages = []

        # Create the vector database once for this document
        st.session_state.vector_store = create_vector_store(
            document_text
        )

    st.success(f"Document uploaded: {uploaded_file.name}")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and "chunks" in message:

            with st.expander("View retrieved information"):

                for i, result in enumerate(message["chunks"], start=1):

                    st.write(f"**Retrieved Chunk {i}**")
                    st.write(result["chunk"])

                    st.write(
                        f"Similarity Score: {result['score']:.3f}"
                    )


# Ask questions
if st.session_state.document_text:

    query = st.chat_input("Ask a question about your notes...")

    if query:

        # Display and store user's question
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.write(query)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching your notes and generating an answer..."):

                try:
                    answer, retrieved_chunks = ask_question(
                    st.session_state.vector_store,
                    query
                    )

                    st.write(answer)

                    with st.expander("View retrieved information"):

                        for i, result in enumerate(
                            retrieved_chunks, start=1
                        ):

                            st.write(f"**Retrieved Chunk {i}**")
                            st.write(result["chunk"])

                            

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "chunks": retrieved_chunks
                    })

                except Exception as e:
                    st.error(f"Something went wrong: {e}")

else:
    st.info("Please upload a .txt document to start asking questions.")
