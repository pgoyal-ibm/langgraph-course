import datetime
import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.output_parsers import (
    JsonOutputToolsParser,
    PydanticToolsParser
)

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_ollama import ChatOllama

from schemas import AnswerQuestion, ReviseAnswer

llm = ChatOllama(model=os.environ["OLLAMA_MODEL"])
json_parser = JsonOutputToolsParser(return_id=True)
pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an expert researcher.
            Current time: {time}

            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximize improvement.
            3. Recommend search queries to research information and improve your answer.
            4. You must provide the missing things, superfluous things and search queries in the response.
            """
        ),
        MessagesPlaceholder("messages"),
        (
            "system",
            "Answer the user's question above using the required format."
        )
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat()
)

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

first_responder_chain = first_responder_prompt_template | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")

revise_instruction = """
Revise your preious answer using the new information.
- You should use the previous critique to add important information to you answer.
    - You MUST include numerical citations in your revised answer to ensure it can be verified.
    - Add a "references" section to the bottom of your answer (which does not count towards the word limit).
        - [1] https://example.com
        - [2] https://example.com
- You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

revisor_chain = actor_prompt_template.partial(first_instruction=revise_instruction) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")

if __name__ == "__main__":
    human_message = HumanMessage(
        content="Write about AI-powered SOC/Autonomous SOC problem domain, list startups that do that and have raised capital."
    )

    chain = first_responder_prompt_template | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion") | pydantic_parser

    res = chain.invoke(input={"messages": [human_message]})
    print("\n##############\n")
    print(res)
    print("\n##############\n")