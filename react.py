from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

MODEL = "lfm2.5-thinking:1.2b"

@tool
def triple(num: float) -> float:
    """
    Tripes the given number.

    Args:
        num: The float number to be tripled.
    Returns:
        The number tripled.
    """
    return float(num) * 3

tools = [TavilySearch(max_results=1), triple]

llm = ChatOllama(model=MODEL, temperature=0).bind_tools(tools)

