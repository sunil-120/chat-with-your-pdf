from langchain_community.document_loaders import PyPDFLoader

PDF_PATH = "data/sample.pdf"   # change to your PDF's real filename

pages = PyPDFLoader(PDF_PATH).load()

print("Number of pages:", len(pages))
print("\nFirst 500 characters of page 1:\n")
print(pages[0].page_content[:500])
print("\nMetadata:", pages[0].metadata)