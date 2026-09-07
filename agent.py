from langchain.messages import HumanMessage, AIMessage 
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langgraph.types import RetryPolicy
from langchain.chat_models import init_chat_model 
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 
from dotenv import load_dotenv 
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore # vectorDB class that takes an embeddings
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from RAG.syntaxRAG import retrieve 
from langgraph.checkpoint.memory import InMemorySaver #fir short term memory
import uuid
from langchain_google_genai import ChatGoogleGenerativeAI  
from MLmodels.queryClassifier import makeClassification 
from schema import HarveyState 
from schema import qualityFormat
from schema import BaseModel 
from RAG.ragtype import WebSearch 
from typing import Any 
import time
import subprocess 
import sqlite3 as sql  
import uuid 
from MLmodels.queryCodingRelated import codingClassification

load_dotenv()
config = {"configurable": {"thread_id": "123"}} 
checkpointer = InMemorySaver() 


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code show your work step by step and explain your process
"""

# def liteSTART(state: HarveyState) -> dict: 
#     return {"useLITEGRAPH": True}


def graphDirect(state: HarveyState): 
    if state["useLITEGRAPH"]: 
        return "lite" 
    else: 
        return "standard" 
     




def isCodingRelated(state: HarveyState) -> dict: 
    """Make another model in sklearn to see if it is coding-related 
    this is used to add guardrails

    and then add it to the state the result and then routing where if it is coding related 
    we go to pre-process query and else then we jump straight to end with a message saying 
    the task is not coding related therefore we cannot help you, and we can make that the AI message by filling that
    in the state and we can have where we fill that as a node itself that jumps to end
    
    """ 
    classification = codingClassification(state["current_message"].content) 
    if classification == "coding": 
        return {"codingRelated": True}
    return {"codingRelated": False}
    


def routeCodingRelated(state: HarveyState) -> str: 
    if state["codingRelated"]: 
        return "preprocess" 
    return "offtopicNode" 

def routeCodingRelatedLITE(state: HarveyState) -> str: 
    if state["codingRelated"]: 
        return "retrieve" 
    return "offtopic" 


def offtopic(state: HarveyState) -> dict:
    otm = "Sorry I cannot help you with this task..."
    return {"current_harvey_response": otm, "messages": [AIMessage(otm)]}

def preprocessQuery(state: HarveyState) -> dict: 
    queryClassification = makeClassification(state["messages"][-1].content)
    queryClassification = queryClassification[0]
    return {"query_status": queryClassification}


def routeQuery(state: HarveyState) -> str: 
    queryRank = state["query_status"] 
    badQueryTypes = ["needs-work", "poor"] 
    # print(queryRank)
    if queryRank in badQueryTypes: 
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
    humanDecision = input(f"Is this recomended query ok to use (y/n only): {newQuery} ") 
    humanDecision = humanDecision.strip(" ")
    if humanDecision == "y": 
        return "retrieve"
    elif humanDecision == "n": 
        return "rewrite"
    else:
        return "end"


    
def startAgent(state: HarveyState) -> dict: 
    response = model.invoke(state["messages"][-5:]) 
    return {"messages": [response], "current_harvey_response": response.content} 


def shouldContinue(state: HarveyState) -> str: 
    if state["messages"][-1].tool_calls: 
        return "tool" 
    else: 
        return "eval"
    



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
    information = "Retrieved the following information to help complete the task at hand:  "
    userQuery = state["messages"][-1].content 
    data = f"create a simple search query to retrieve information from search engine regarding the following user-request: {userQuery}" 
    query = searchQueryModel.invoke(data)

    documents = retrieve(query["search_query"]) 
    for doc in documents:
        information += doc.page_content

    response = plainModel.invoke([HumanMessage(information)])
    return {"retrieved_info": information}


@tool 
def compileCode(command: str) -> str: 
    """
    Compiles the code in the terminal to check if the code runs  
    consider it checking the code and this is mandatory to use with every task related to coding

    Args: 
    - command: str (the command that should be exexcuted in the terminal)  

    Returns: 
    - message where the error is returned 
    """ 
    terminalResponse = subprocess.run(command, capture_output=True, text=True) 
    if terminalResponse.returncode == 0: 
        return f"The code has compiled successfuly"
    else: 
        return f"There was an error when compiling the code: {terminalResponse.stderr}"


def evaluateNode(state: HarveyState) -> HarveyState: 
    prompt = f"Rate the usefulness of the following information with respect to the current task: {state['retrieved_info']}" 
    userPrompt = HumanMessage(content=prompt)
    retrievedQuality = evaluationModel.invoke([userPrompt]) 
    print(retrievedQuality.retrieved_info_quality)
    return {"retrieved_info_quality": retrievedQuality.retrieved_info_quality} 


def confidenceRouter(state: HarveyState) -> str: 
    if state["retrieved_info_quality"] > 70: 
        return "save" 
    else: 
        return "retrieve"


def saveChatData(state: HarveyState) -> dict: 
    createQuery = """
    create table if not exists harveyChats(
        chat_id text primary key, 
        harveyResponse text, 
        user_query text,
        retrieved_Info text, 
        infoHelpfulness float
    )
    """ 
    chat_id = uuid.uuid4().int 
    chat_id = str(chat_id) 
    userQuery = state["current_message"].content 
    harveyResponse = state["current_harvey_response"] 
    retrievedInfo = state["retrieved_info"] 
    helpfulness = state["retrieved_info_quality"] 
    data = (chat_id, harveyResponse, userQuery, retrievedInfo, helpfulness)
    conn = sql.connect("harvey.db")
    cursor = conn.cursor() 
    cursor.execute(createQuery) 
    cursor.execute("insert into harveyChats values (?, ?, ?, ?, ?)", data) 
    conn.commit()
    return {"databaseTransaction": True}


@tool
def checkPreviousChats(query: str) -> str:
    """Queries the Database for previous chats
    
    SCHEMA OF harveyChats table: 
        harveyResponse: text, 
        user_query text, 
        retrieved_Info text, 
        infoHelpfulness float

    Args: 
    - query (SQL query for Database)

    Return: 
    - String f'You have queried the harveyChats table and the query has retrieved the following results {records}'
    
    """
    conn = sql.connect("harvey.db")
    cursor = conn.cursor() 
    cursor.execute(query) 
    results = cursor.fetchall() 
    return f"You have successfully queried harveyChats table and retrieved the following results {results}"




model = init_chat_model(model="qwen3:8b", model_provider="ollama").bind_tools([compileCode, appendFile, writeFile, checkPreviousChats])  
plainModel = init_chat_model(model="qwen3:8b", model_provider="ollama") 
evaluationModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(qualityFormat)
searchQueryModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(WebSearch)
graph = StateGraph(HarveyState)  
toolsNode = ToolNode([compileCode, appendFile, writeFile, checkPreviousChats], name="toolsNode", messages_key="messages") 
liteSubGraph = StateGraph(HarveyState)

#SubGraph
liteSubGraph.add_node(offtopic) 
liteSubGraph.add_node(retrieveSyntax)  
liteSubGraph.add_node(startAgent) 
liteSubGraph.add_node(isCodingRelated) 
liteSubGraph.add_edge(START, "isCodingRelated")
liteSubGraph.add_conditional_edges("isCodingRelated", routeCodingRelatedLITE, {"retrieve": "retrieveSyntax", "offtopicNode": "offtopic"})
liteSubGraph.add_edge("retrieveSyntax", "startAgent") 
liteSubGraph.add_edge("startAgent", END) 
liteSubGraph.add_edge("offtopic", END) 
subapp = liteSubGraph.compile(checkpointer) 
subapp.get_graph().draw_png("subapp.png")
#Parent Graph 
graph.add_node("subapp", subapp)
graph.add_node(isCodingRelated) 
graph.add_node(offtopic) 
graph.add_node(startAgent, retry_policy=RetryPolicy(max_attempts=3, initial_interval=1.0)) 
graph.add_node(preprocessQuery) 
graph.add_node(rewriteQuery) 
graph.add_node(retrieveSyntax) 
graph.add_node(toolsNode)  
graph.add_node(evaluateNode) 
graph.add_node(saveChatData) 
graph.add_conditional_edges(START, graphDirect, {"lite": "subapp", "standard": "isCodingRelated"})
# graph.add_edge(START, "isCodingRelated")
graph.add_conditional_edges(
    "preprocessQuery", 
    routeQuery, 
    {"rewrite": "rewriteQuery", "retrieve": "retrieveSyntax"}

) 
graph.add_conditional_edges(
    "rewriteQuery", 
    queryAuthRoute, 
    {"retrieve": "retrieveSyntax", "rewrite": "rewriteQuery", "end": END}

) 
graph.add_edge("retrieveSyntax", "startAgent")  
graph.add_conditional_edges("startAgent", shouldContinue, {"tool": "toolsNode", "eval": "evaluateNode"})
graph.add_edge("toolsNode", "startAgent") 
graph.add_conditional_edges(
    "evaluateNode", 
    confidenceRouter, 
    {"save": "saveChatData", "retrieve": "retrieveSyntax"}
    
) 
graph.add_conditional_edges("isCodingRelated", routeCodingRelated, {"preprocess": "preprocessQuery", "offtopicNode": "offtopic"})
graph.add_edge("saveChatData", END)
graph.add_edge("offtopic", END) 
app = graph.compile(checkpointer) 
app.get_graph().draw_png("g.png")

# response = app.invoke({"messages": [HumanMessage("What is the lowest calorie fruit")], "current_message": HumanMessage("What is the lowest calorie fruit")}, config)

def getResponse(query: str):
    response = app.invoke({"messages": [HumanMessage(query)], "current_message": HumanMessage(query), "useLITEGRAPH": False}, config)
    return response

def subGraphResponse(query: str): 
    response = subapp.invoke({"messages": [HumanMessage(query)], "current_message": HumanMessage(query), "useLITEGRAPH": True}, config)
    return response



