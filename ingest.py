from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCS_DIR, DB_DIR = "docs", "chroma_db"

# 1. Load
txt = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader,
                      loader_kwargs={"encoding": "utf-8-sig"}).load()
pdf = DirectoryLoader(DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader).load()
documents = txt + pdf
print(f"Loaded {len(documents)} documents")

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# 3. Embed + store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
print("Stored in", DB_DIR)
