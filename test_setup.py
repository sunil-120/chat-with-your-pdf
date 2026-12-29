import os
from dotenv import load_dotenv, find_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

_ = load_dotenv(find_dotenv())
API_KEY = os.environ["GEMINI_API_KEY"]

MODEL = "gemini-3.5-flash-lite"        # use the name that worked for you before
EMBED_MODEL = "gemini-embedding-001"   # check ai.google.dev if this errors

# Test 1: the chat model
llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=API_KEY)
reply = llm.invoke("Say hello in one short sentence.")
print("Chat model reply:", reply.content)

# Test 2: the embedding model
embedding = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=API_KEY)
vector = embedding.embed_query("squats build strong legs")
print("Embedding length:", len(vector))