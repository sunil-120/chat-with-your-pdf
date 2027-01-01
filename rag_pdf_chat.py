import os
import time
from dotenv import load_dotenv, find_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

PDF_PATH = "data/notes.pdf"            
DB_DIR = "chroma_db"                   
MODEL = "gemini-3.5-flash-lite"        
EMBED_MODEL = "gemini-embedding-001" 
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
USE_MMR = False                        #similarity worked better on our tests
TOP_K = 4                            
PAGE_OFFSET = 1                        #shown page was 1 behind, so add 1

_ = load_dotenv(find_dotenv())
API_KEY = os.environ["GEMINI_API_KEY"]

llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=API_KEY)

embedding = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=API_KEY)

def get_text(response):
    """Gemini sometimes returns a list of content blocks instead of a string.
    This always gives back plain text."""
    if isinstance(response.content, str):
        return response.content
    return "".join(
        block.get("text", "")
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )

def page_of(doc):
    """Page number for display, adjusted to match the PDF viewer."""
    page = doc.metadata.get("page")
    if isinstance(page, int):
        return page + PAGE_OFFSET
    return "?"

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
        for attempt in range(3):              # retry if the API is busy
            try:
                vectordb.add_documents(batch)
                break
            except Exception as e:
                print(f"  Error: {e}\n  Retrying in 20s...")
                time.sleep(20)
        print(f"  Stored {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
        time.sleep(1)
    return vectordb


answer_prompt = ChatPromptTemplate.from_template(
    """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."
Keep the answer clear and short.

Context:
{context}

Question: {question}

Answer:"""
)


def ask(question, retriever):
    docs = retriever.invoke(question)

    context = "\n\n".join(d.page_content for d in docs)

    answer = get_text(
        llm.invoke(answer_prompt.invoke({
            "context": context,
            "question": question,
        }))
    )
    return answer, docs


if __name__ == "__main__":
    vectordb = build_or_load_vectordb()
    print("Chunks in the DB:", vectordb._collection.count())

    if USE_MMR:
        retriever = vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={"k": TOP_K, "fetch_k": 10, "lambda_mult": 0.8},
        )
    else:
        retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

    print("\nChat with your PDF! Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            break

        try:
            answer, docs = ask(question, retriever)
        except Exception as e:
            print("Error:", e, "\n")
            continue

        print("\nAssistant:", answer)

        print("\nSources:")
        for d in docs:
            print(f"  - page {page_of(d)}: {d.page_content[:80]!r}...")
        print()