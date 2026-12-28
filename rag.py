import os, sys
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

PROMPT = """You are a customer support assistant.
Answer the question using the context below.
You may make simple logical inferences from the context. For example, if the
context says international shipping is not available, then shipping to the USA
is not available either.
Only say "I don't know" if the context has no information related to the question.
Keep the answer short.

Context:
{context}

Question: {question}"""

def answer(question, k=2):
    # 1. Retrieve
    docs = db.similarity_search(question, k=k)
    context = "\n\n".join(d.page_content for d in docs)

    # 2. Generate
    prompt = PROMPT.format(context=context, question=question)
    resp = client.models.generate_content(model=MODEL, contents=prompt)
    return resp.text, docs

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    text, docs = answer(q)
    print("\nAnswer:", text)
    print("\nSources:", {d.metadata.get("source") for d in docs})
