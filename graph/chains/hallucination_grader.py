from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

MODEL = "lfm2.5-thinking:1.2b"

llm = ChatOllama(model=MODEL, temperature=0)

class GradeHallucations(BaseModel):
    """
    Binary score for Hallucination present in the generated answer.
    """
    binary_score: bool = Field(description="Answer is grounded in facts, 'yes' or 'no'.")

structured_llm_grader = llm.with_structured_output(GradeHallucations)

system = """
    You are a grader assessing whether an LLM generation is grounded in / supported by a set of documents.
    Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts, 'No' otherwise.
"""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts:\n\n {documents} \n\n LLM generation: {generation}")
    ]
)

hallucination_grader_chain: RunnableSequence = hallucination_prompt | structured_llm_grader