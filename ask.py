import sys
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

question = " ".join(sys.argv[1:]) or input("Question: ")
results = db.similarity_search_with_score(question, k=2)

for doc, score in results:
    print(f"\n[distance {score:.2f}] source: {doc.metadata.get('source')}")
    print(doc.page_content)
