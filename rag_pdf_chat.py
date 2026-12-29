from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "data/sample.pdf"   
CHUNK_SIZE = 500              
CHUNK_OVERLAP = 50         

pages = PyPDFLoader(PDF_PATH).load()
print("Number of pages:", len(pages))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)
chunks = splitter.split_documents(pages)

print("Number of chunks:", len(chunks))
print("\nFirst chunk:\n")
print(chunks[0].page_content)
print("\nLength of first chunk:", len(chunks[0].page_content))
print("Metadata:", chunks[0].metadata)

print("\nEnd of chunk 0:  ", chunks[0].page_content[-80:])
print("Start of chunk 1:", chunks[1].page_content[:80])