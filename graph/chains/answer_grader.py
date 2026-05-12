from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

MODEL = "lfm2.5-thinking:1.2b"

llm = ChatOllama(model=MODEL, temperature=0)

class GradeAnswer(BaseModel):
    """
    Binary score for if the answer addresses the question.
    """
    binary_score: bool = Field(description="Whether answer addresses the question, 'yes' or 'no'.")

answer_grader_llm = llm.with_structured_output(GradeAnswer)

system = """
    You are a grader assessing whether an answer addresses / resolves the question.
    Give a binary score 'yes' or 'no'. 'Yes' means that the answer resolves the question.
"""

answer_grader_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}")
    ]
)

answer_grader_chain: RunnableSequence = answer_grader_prompt | answer_grader_llm