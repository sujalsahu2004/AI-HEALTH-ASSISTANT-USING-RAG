import os
from dotenv import load_dotenv

# PDF Loader
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# FOR DATA BASE 
from langchain_chroma import Chroma

# LLM MODEL
from langchain_groq import ChatGroq

# prompt 
from langchain_core.prompts import ChatPromptTemplate

# chain 
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.runnables import RunnableLambda
# api loader
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

print("=" * 50)
print("Loading PDF files...")
print("=" * 50)

# main code for loader next two line only
loader = PyPDFDirectoryLoader("data")
documents = loader.load()

print(f"Total Pages Loaded: {len(documents)}")

print("\nFirst Document Information")
print("-"*40)

print("Source :")
print(documents[0].metadata["source"])

print("\nPage Number :")
print(documents[0].metadata["page"])

print("\nFirst 500 Characters :\n")

print(documents[0].page_content[:500])

print(f"Total Documents (Pages): {len(documents)}")

print("\nFirst Document Metadata:")
print(documents[0].metadata)

# now we do chunking 



text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(len(chunks))
print(chunks[0].page_content)

# now we do embedding 
# ==================================================
# STEP 4 : LOAD EMBEDDING MODEL
# ==================================================

print("=" * 50)
print("Loading Embedding Model...")
print("=" * 50)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded Successfully!")

#Vector Database (Chroma)
# ==========================================
# STEP 5 : CREATE VECTOR DATABASE
# ==========================================

print("=" * 50)
print("Creating Vector Database...")
print("=" * 50)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="vector_db"
)

print("Vector Database Created Successfully!")

# NOW WE CREATE RETRIVER 
print("=" * 50)
print("Creating Retriever...")
print("=" * 50)

retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20
    }
)

print("Retriever Created Successfully!")

# make objective for llm 
print("=" * 50)
print("Loading LLM...")
print("=" * 50)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=GROQ_API_KEY
)

print("LLM Loaded Successfully!")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# now we make prompt templete 
# ==============================================
# STEP 8 : CREATE PROMPT TEMPLATE
# ==============================================

print("=" * 50)
print("Creating Prompt Template...")
print("=" * 50)

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI Health Assistant.

Answer the user's question ONLY using the provided context.

If the answer is not available in the context, reply:

"I could not find this information in the provided medical documents."

Context:
{context}

Question:
{input}
""")

print("Prompt Template Created Successfully!")



# create RAG CHAIN 

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

rag_chain = (
    {
        "context":lambda x: format_docs(retriever.invoke(x)),
        "input": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

while True:

    question = input("\nAsk Your Health Question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("Thank You!")
        break

    response = rag_chain.invoke(question)

    print("\n" + "="*50)
    print("Answer")
    print("="*50)
    print(response)


