from typing import Any, Dict

from graph.state import GraphState

from graph.chains.generation import generation_chain

def generate(state: GraphState) -> Dict[str, Any]:
    """
    Generates the final answer for the question in the state with the documents as context.
    """
    print("--- GENERATING ANSWER ---")
    question = state["question"]
    docs = state["documents"]

    answer = generation_chain.invoke(
        {"question": question, "context": docs}
    )

    return {
        "documents": docs,
        "question": question,
        "generation": answer
    }