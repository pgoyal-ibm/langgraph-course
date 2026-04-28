from typing import Any, Dict

from graph.state import GraphState

from ingestion import retriever

def retrieve(state: GraphState) -> Dict[str, Any]:
    """
    Retrieves the documents from Chroma DB for the given question in the state.
    """
    print("--- RETRIEVING ---")
    question = state["question"]

    documents = retriever.invoke(question)

    return {
        "documents": documents,
        "question": question # Just for caution, not really needed.
    }