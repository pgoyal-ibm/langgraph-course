from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

MODEL = "lfm2.5-thinking:1.2b"

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a viral Twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet.
            Always provide detailed recommendations, including requests for length, virality, style, etc.
            """
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a Twitter techie influencer assistent tasked with writing excellent Twitter posts.
            Generate the best Twitter post possible for the user's request.
            If the user proides critique, respond with a revised version of your previous attempts.
            """
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

llm = ChatOllama(model=MODEL)

generation_chain = generation_prompt | llm
reflection_chain = reflection_prompt | llm