import os
import time
from dotenv import load_dotenv, find_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "data/sample.pdf"           
DB_DIR = "chroma_db"                  
EMBED_MODEL = "gemini-embedding-001"  
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
USE_MMR = False   # similarity worked better than mmr on our test questions
TOP_K = 4

_ = load_dotenv(find_dotenv())
API_KEY = os.environ["GEMINI_API_KEY"]

embedding = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=API_KEY)


def load_and_split():
    pages = PyPDFLoader(PDF_PATH).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    print(f"Loaded {len(pages)} pages, made {len(chunks)} chunks")
    return chunks


def build_or_load_vectordb():
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        print("Loading existing vector DB...")
        return Chroma(persist_directory=DB_DIR, embedding_function=embedding)

    print("Building vector DB (runs once)...")
    chunks = load_and_split()

    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embedding)
    batch_size = 20
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        for attempt in range(3):              
            try:
                vectordb.add_documents(batch)
                break
            except Exception as e:
                print(f"  Error: {e}\n  Retrying in 20s...")
                time.sleep(20)
        print(f"  Stored {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
        time.sleep(1)                         
    return vectordb


def show_chunks(label, docs):
    print(f"\n--- {label} ---")
    for i, d in enumerate(docs, 1):
        page = d.metadata.get("page", "?")
        page = page + 1 if isinstance(page, int) else page   # pages start at 0
        print(f"[{i}] page {page}: {d.page_content[:200]!r}")


if __name__ == "__main__":
    
    vectordb = build_or_load_vectordb()
    print("Chunks in the DB:", vectordb._collection.count())

    if USE_MMR:
        retriever = vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={"k": TOP_K, "fetch_k": 10, "lambda_mult": 0.8},
        )
        label = "MMR retriever"
    else:
        retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})
        label = "Similarity retriever"

    print(f"\nUsing: {label} (k={TOP_K})")
    print("Ask questions about your PDF. Type 'quit' to exit.")

    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            break
        show_chunks(label, retriever.invoke(question))