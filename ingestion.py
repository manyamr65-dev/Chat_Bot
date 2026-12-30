
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing from .env")

DB_PATH = "./chroma_db_gemini"
DOCUMENTS_PATH = Path("./documents")

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


def create_vector_database():

    DOCUMENTS_PATH.mkdir(exist_ok=True)

    all_documents = []

    for file_path in DOCUMENTS_PATH.iterdir():

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension == ".pdf":
            loader = PyPDFLoader(str(file_path))

        elif extension in [".txt", ".md"]:
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

        else:
            continue

        documents = loader.load()

        for document in documents:
            document.metadata["source"] = file_path.name

        all_documents.extend(documents)

    if not all_documents:
        raise ValueError(
            "No readable PDF, TXT or MD documents found."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(all_documents)

    vector_database = Chroma(
        collection_name="my_knowledge",
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )

    vector_database.delete_collection()

    vector_database = Chroma(
        collection_name="my_knowledge",
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )

    vector_database.add_documents(chunks)

    return len(chunks)
