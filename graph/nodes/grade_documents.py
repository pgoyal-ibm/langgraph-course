from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader_chain, GradeDocuments
from graph.state import GraphState

def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether the retrieved documents are relevant to the question, if any document is not relevant, we will set a flag to run web search.

    Args:
        state (dict): The current graph state.
    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state.
    """
    print("--- CHECKING RELEVANT DOCUMENTS TO THE QUESTION ---")
    question = state["question"]
    documents = state["documents"]

    filtered_relevant_documents = list()
    web_search = False
    for doc in documents:
        res: GradeDocuments = retrieval_grader_chain.invoke(
            {"question": question, "document": doc.page_content}
        )

        if res.binary_score == "yes":
            print("--- GRADE: DOCUMENT RELEVANT ---")
            filtered_relevant_documents.append(doc)
        else:
            print("--- GRADE: DOCUMENT NOT RELEVANT ---")
            web_search = True
    
    return {
        "documents": filtered_relevant_documents,
        "web_search": web_search,
        "question": question # Not really needed, but just to be sure
    }