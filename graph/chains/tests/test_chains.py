from dotenv import load_dotenv

load_dotenv()

from pprint import pprint

from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader_chain
from graph.chains.generation import generation_chain
from ingestion import retriever

def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader_chain.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "yes"

    return

def test_retrieval_grader_answer_no() -> None:
    question = "Harry Potter"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader_chain.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "no"

    return

def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke(
        {"question": question, "context": docs}
    )
    pprint(generation)

    return