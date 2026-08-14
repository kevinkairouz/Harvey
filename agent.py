from langchain.messages import HumanMessage, AIMessage 
# from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain.chat_models import init_chat_model 
from schema import HarveyState, AgentMorale
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 
from dotenv import load_dotenv 
from database.database import fetchRecords, insertRecord 
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore 
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document 
from RAG.syntaxRAG import retrieve 
from langgraph.checkpoint.memory import InMemorySaver 
import uuid
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
config = {"configurable": {"thread_id": "123"}} 
checkpointer = InMemorySaver() 


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code show your work step by step and explain your process
""" 


def getQuery(state: HarveyState) -> dict: 
    return {}

def preprocessQuery(state: HarveyState) -> str: 

    #In future versions will use sklearn or torch to make an ML model that classifies these thigns and make my own dataset to show the rules and classificatiosn 
    #for Harvey 1.0 we will use google gemini for classifying
    response = measureModel.invoke(state["messages"]) 
    rewriteNeeded = ["poor", "needsWork", "minorErrors", "confusing"] 
    print(response)
    if response["queryQuality"] in rewriteNeeded: 
        return "rewrite" 
    else: 
        return "retrieve"

def rewriteQuery(state: HarveyState) -> dict: 
    sysprompt = "please rewrite this user's message for clarity your response should only be the rewritten user message: " 
    sysprompt += state["messages"][-1].content  
    sys = HumanMessage(sysprompt)
    newQuery = model.invoke([sys]) 
    return {"messages": [HumanMessage(newQuery.content)]}




def queryAuthRoute(state: HarveyState) -> str:
    newQuery = state.get("messages")[-1].content
    humanDecision = input(f"Is this recomended query ok to use (y/n only): {newQuery}")
    if humanDecision == "y": 
        return "retrieve"
    elif humanDecision == "n": 
        return "rewrite"
    else:
        return "end"


    
def startAgent(state: HarveyState) -> dict: 
    response = model.invoke(state["messages"][-5:]) 
    return {"messages": [response]} 


def shouldContinue(state: HarveyState) -> str: 
    lastMessage = state["messages"][-1] 
    if not lastMessage.tool_calls: 
        return "end"
    else: 
        return "tool"


@tool 
def writeFile(filename: str, code: str) -> str:
    """
    Writes to a file with the correct file extension (.py, .java, .cpp, .js, .html) 
    Args: 
    - filename: str (name of the file with correct extension e.g program.py) 
    - code: str (the code for the specific file)

    Return type (str): 
    - returns f"Wrote to {filename}"
    
    """ 
    with open(filename, "w") as file:  
        file.write(code) 
    return f"Wrote to {filename}" 

@tool
def appendFile(filename: str, code: str) -> str: 
    """
    Appends to a file with the correct file extension (.py, .java, .cpp, .js, .html) 

    Args: 
    - filename: str (name of the file that we will append to with the correct file extension) 
    - code: str (the code that we will append to the file)
    
    Return type (str): 
    - return f"Appended to {filename}: 

    """
    with open(filename, "a") as file: 
        file.write(code) 
    return f"Appended to {filename}"  

def retrieveSyntax(state: HarveyState) -> dict: 
    """
    Retrieves syntax and information about concepts in a desired programming language
    This function returns all relevant information 

    Args:  
    - searchQuery: str 
    - numResults: int (amount of texts/relevant texts we want back) 

    Return type:  
    fSuccessfully retreived the following information {information}
    """ 
    information: list[str] = [] 
    data = "create a web-search query to assist with the following request " 
    userQuery = state["messages"][-1].content 
    data += userQuery  
    query = model.invoke(data)

    documents = retrieve(query.content, 5) 
    response = model.invoke(["Keep this information in mind as this is useful for you to know", documents])
    return {"messages": [response]}










codingTools = ToolNode([writeFile, appendFile], name="codingTools", messages_key="messages")
# retrieveNode = ToolNode([retrieveSyntax], name="retrieveNode", messages_key="messages")

model = init_chat_model(model="llama3.1", model_provider="ollama")
measureModel = model.with_structured_output(AgentMorale) 
model = model.bind_tools([writeFile, appendFile])
graph = StateGraph(HarveyState) 
graph.add_node(startAgent) 
graph.add_node(getQuery)
graph.add_node(rewriteQuery) 
graph.add_node(codingTools) 
graph.add_node(retrieveSyntax)
graph.add_edge(START, "getQuery") 
graph.add_conditional_edges(
    "getQuery", 
    preprocessQuery, 
    {"rewrite": "rewriteQuery", "retrieve": "retrieveSyntax"}
) 
graph.add_conditional_edges(
    "rewriteQuery", 
    queryAuthRoute, 
    {"retrieve": "retrieveSyntax", "rewrite": "rewriteQuery", "end": END} 

) 
graph.add_conditional_edges(
    "startAgent", 
    shouldContinue, 
    {"end": END, "tool": "codingTools"}
) 

graph.add_edge("retrieveSyntax", "startAgent")

graph.add_edge("codingTools", "startAgent")  
cg = graph.compile(checkpointer=checkpointer)  
cg.get_graph().draw_png("g.png")
# response = cg.invoke({"messages": [HumanMessage("create a hello world program in cpp")]}, config)
# print(response)