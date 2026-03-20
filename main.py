import asyncio
from typing import TypedDict,Annotated,Optional
from langchain_core.messages import AnyMessage,SystemMessage,HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

from dotenv import load_dotenv

from tools import(
get_n_random_words,
get_n_random_words_by_difficulty_level,
translate_words
)
load_dotenv()

#This is like the short term memory of the agent
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage],add_messages]
    source_language: Optional[str]
    number_of_words: Optional[int]
    word_difficulty: Optional[str]
    target_language: Optional[str]
#Tools:these are additional capabilities the agent can use to achieve a goal
local_tools=[
    get_n_random_words,
    get_n_random_words_by_difficulty_level,
    translate_words
]
async def setup_tools():
    return [*local_tools]
#The assistant function :this act like the central planner of the agent, allowing the LLM
#to decompose a problem ,evaluate the steps already carried out, and select which tools to use

def assistant (state: AgentState):
    textual_description_tools="""def get_n_random_words(language:str,n:int,)->list:
     Selects a specified number of random words from a language specific word list.
    The function reads a JSON file containing words for the specified language
    from a predefined directory .It then selects 'n' random words from the file and returns
    them in a list.

    :param language :a string representing the language for which to fetch the word list.
    :param n :An integer specifying the number of random words to retrieve
    :return :A list containing 'n' randomly selected words.
    def get_n_random_words_by_difficulty_level(language:str,difficulty_level:str,
                                           n:int)->list:
     Retrieves a specified number of random words filtered by a given difficulty level.
    from a word list corresponding to a specific language.The function reads the word list from a
    JSON file located in the directory 'data/{language}/word-list-cleaned.json'

    :param language :The language of the wordlist
    :type language : str
    :param difficulty_level :The difficulty level to filter words by.Possible values depend
    on the data structure in the JSON file.The valid values are 'beginner','intermediate','advanced'
    :type difficulty_level :str
    :param n :The number of random words to retrieve
    :type n :int
    :return :A list containing 'n' random words filtered by the specified difficulty level.
    :rtype :list
    
    def translate_words(random_words: list,
                    source_language: str,
                    target_language: str) ->dict:
    
    Translates a list of words from a source language to a target language using a language model.The
    method ensures output is in the expected JSON format,
    containing translations corresponding to the provided input words.

    :param random_words: A list of words to be translated
    :param source_language: The language of the input words
    :param target_language: The language to translate the words into
    :return: A Dictionary containing the translations with the structure:
        {"translations":[{"source":"<original>","target":"<translated>"}, ...]}.

    """

    sys_message = SystemMessage(content=f""" You have access to following tools:{textual_description_tools}
                            
                                You are a helpful language learning assistant.
                                The user is going to give you a command
                                Your job is to check:
                                1.Which source language the user wants words from.
                                2.How many words they want.
                                3.Whether they want words of a specific difficulty or just random words.
                                4.Whether they want these words translated into target language.
                                Here are some example workflows:
                                
                                input:Get random 20 words in spanish
                                source language:Spanish
                                number of words:20
                                
                                input:Get random 10 hard words in German
                                source language:German
                                number of words:10
                                word difficulty:advanced
                                
                                input:Get 5 basic words in English and translate them to Spanish
                                source language:English
                                number of words:5
                                word difficulty:basic
                                target language:Spanish
                                 
""")
    #the LLM : the model that will act  as the reasoning engine at the center of the agent
    #Reasoning LLms work best in this role
    tools=assistant.tools if hasattr(assistant,'tools')else[]
    llm=ChatOllama(model="qwen3:8b",
                   temperature=0.7)
    llm_with_tools=llm.bind_tools(tools)

    return {
        "messages":[llm_with_tools.invoke([sys_message]+state["messages"])],
        "source_language": state["source_language"],
        "number_of_words": state["number_of_words"],
        "word_difficulty": state["word_difficulty"],
        "target_language": state["target_language"],
    }
async def build_graph():
    """Build the state graph with properly initialized tools"""
    tools=await setup_tools()
    assistant.tools=tools #Store tools for access in assistant function
    builder=StateGraph(AgentState)
    builder.add_node("assistant",assistant)
    builder.add_node("tools",ToolNode(tools))
    builder.add_edge(START,"assistant")
    builder.add_conditional_edges(
        "assistant",
        tools_condition
    )
    builder.add_edge("tools","assistant")

    return builder.compile()
async def main():
    """main async function to run the application."""
    react_graph = await build_graph()
    user_prompt = "Please get 5 basic words in English and translate them to Spanish."

    messages = [HumanMessage(content=user_prompt)]
    #use ainvoke instead of invoke for async execution
    result = await react_graph.ainvoke({
        "messages":messages,
        "source_language":None,
        "number_of_words":None,
        "word_difficulty":None,
        "target_language":None,
    })
    print(f"Final messages: {result['messages'][-1].content}")
if __name__ == "__main__":
    asyncio.run(main())