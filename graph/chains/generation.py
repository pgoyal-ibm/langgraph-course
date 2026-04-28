from langsmith import Client
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

MODEL = "lfm2.5-thinking:1.2b"

llm = ChatOllama(model=MODEL, temperature=0)

# Pulling the RAG prompt from the Langsmith
prompt = Client().pull_prompt("rlm/rag-prompt")

generation_chain = prompt | llm | StrOutputParser()