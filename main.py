from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generation_chain, reflection_chain

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

REFLECT = "reflect"
GENERATE = "generate"

def generation_node(state: MessageGraph):

    # Running the generation chain
    generated_message = generation_chain.invoke(
        {
            "messages": state.get("messages")
        }
    )
    return {"messages": [generated_message]}

def reflection_node(state: MessageGraph):
    # Running the reflection chain
    res = reflection_chain.invoke({"messages": state.get("messages")})
    # Casting AI response to Human message to augment user output for reflection and regeneration if needed for better result
    return {"messages": [HumanMessage(content=res.content)]}

builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

def should_continue(state: MessageGraph):
    if len(state.get("messages")) > 2:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_continue, path_map={END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    print("Hello Reflection Agent from Langgraph Course!")
    input = HumanMessage(
        content="""
        Make this tweet better:
            @LangChainAI
            - New Tool Calling feature is underrated.
            After a long wait it is here - making the implementation of agents across different models with function calling - super easy.
            Made a video covering the newest blog post.
        """
    )

    res = graph.invoke(input)
    print(res)