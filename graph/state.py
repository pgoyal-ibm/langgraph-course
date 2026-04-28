from typing import List, TypedDict

class GraphState(TypedDict):
    """
    Represents the state of the graph.

    Attributes:
        question: The question from the user.
        generation: The LLM generated output.
        web_search: Whether to add web search.
        documents: The list of documents (either from Chroma DB or from Web Search).
    """
    question: str
    generation: str
    web_search: bool
    documents: List[str]