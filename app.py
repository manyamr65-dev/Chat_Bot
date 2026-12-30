
import streamlit as st
from pathlib import Path

from ingestion import create_vector_database
from rag import generate_answer

st.set_page_config(
    page_title="College AI Chatbot",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College AI Chatbot")
st.write("Ask questions about your college documents.")

# Create documents folder
Path("documents").mkdir(exist_ok=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:

    st.header("📄 Document Management")

    uploaded_files = st.file_uploader(
        "Upload your college documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if st.button("Add documents and index", use_container_width=True):

        if uploaded_files:

            try:
                for uploaded_file in uploaded_files:

                    file_path = (
                        Path("documents")
                        / Path(uploaded_file.name).name
                    )

                    file_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                with st.spinner("Processing and indexing documents..."):

                    total_chunks = create_vector_database()

                st.success(
                    f"Successfully indexed {total_chunks} document chunks!"
                )

            except Exception as error:

                st.error(f"Indexing error: {error}")

        else:

            st.warning("Please upload documents first.")

    st.divider()

    if st.button("Clear chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            st.caption(
                "Sources: " + ", ".join(message["sources"])
            )


# Chat input
question = st.chat_input("Ask something about your college...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Convert previous messages into LangChain messages
    history = []

    for message in st.session_state.messages[:-1]:

        if message["role"] == "user":
            history.append(
                __import__(
                    "langchain_core.messages",
                    fromlist=["HumanMessage"]
                ).HumanMessage(content=message["content"])
            )

        elif message["role"] == "assistant":
            history.append(
                __import__(
                    "langchain_core.messages",
                    fromlist=["AIMessage"]
                ).AIMessage(content=message["content"])
            )

    with st.chat_message("assistant"):

        with st.spinner("Finding your answer..."):

            try:

                result = generate_answer(
                    question,
                    history
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(f"Error: {error}")
