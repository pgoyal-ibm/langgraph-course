from typing import Any, Dict

from graph.state import GraphState

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

web_search_tool = TavilySearch(max_results=3)

def web_search(state: GraphState) -> Dict[str, Any]:
    """
    Searches the web for the question in the current state.
    """
    print("--- WEB SEARCH ---")
    question = state["question"]
    documents = state["documents"]

    tavily_results = web_search_tool.invoke({"query": question})["results"]

    joined_tavily_result = "\n".join(
        [tavily_result["content"] for tavily_result in tavily_results]
    )

    web_result = Document(page_content=joined_tavily_result)
    
    if documents is None:
        documents = [web_result]
    else:
        documents.append(web_result)
    
    return {
        "documents": documents,
        "question": question # Not really needed, but just in case.
    }
