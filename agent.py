from langchain.messages import HumanMessage, AIMessage 
# from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain.chat_models import init_chat_model 
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 
from dotenv import load_dotenv 
from database.database import fetchRecords, insertRecord  
from database.dbresponse import DatabaseResponse
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore # vectorDB class that takes an embeddings
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from RAG.syntaxRAG import retrieve 
from langgraph.checkpoint.memory import InMemorySaver #fir short term memory
import uuid
from langchain_google_genai import ChatGoogleGenerativeAI  
from queryClassifier import makeClassification 
from schema import HarveyState 
from schema import qualityFormat
from schema import BaseModel 
from RAG.ragtype import WebSearch 
from typing import Any

import subprocess

#TODO: create a db node for sqlite3


load_dotenv()
config = {"configurable": {"thread_id": "123"}} 
checkpointer = InMemorySaver() 


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code show your work step by step and explain your process
""" 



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
    data = f"create a search query to retrieve information from search engine regarding the following user-request: {userQuery}" 
    # data += userQuery  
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
        return "end" 
    else: 
        return "retrieve"

#TODO: add db action as a node and add routeDb action as the conditional edge and figure out 
# if routeDB goes to the start or the End and use the retry policy 
# - also implement retry policy to the ddg node in case some error happens
"""Inserts into the DB and gives us a transaction result either being true it worked or false something happened"""
def databaseAction(state: HarveyState) -> dict: 
    #Add retry policy into this node it will have 3 retries and also add a retry policy for the ddg search
    userQuery = state["current_message"].content 
    harveyResponse = state["current_harvey_response"] 
    retrievedInfo = state["retrieved_info"] 
    helpfulness = state["retrieved_info_quality"] 
    transactionResult = insertRecord(harveyResponse, userQuery, retrievedInfo, helpfulness) 
    return {"databaseTransaction": transactionResult.actionSuccess}

"""Routes the DB transaction result and if good we go to tools if not we either go to the end or we give retrypolicy"""
def routeDatabaseAction(state: HarveyState) -> str: 
    if state["databaseTransaction"]: 
        return "tools" 
    else: 
        return "startAgent"


@tool
def checkPreviousChats(query: str) -> str: 
    results = fetchRecords(query) 

    """Write the description of tool here"""
    ...

#TODO: make the sql node here it goes startAgent -> db -> tools -> shouldContinue
#or the node can be after evaluation it does a full round trip around the graph 

model = init_chat_model(model="qwen3:8b", model_provider="ollama").bind_tools([compileCode, appendFile, writeFile])  
plainModel = init_chat_model(model="qwen3:8b", model_provider="ollama") 
evaluationModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(qualityFormat)
searchQueryModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(WebSearch)
graph = StateGraph(HarveyState)  
toolsNode = ToolNode([compileCode, appendFile, writeFile], name="toolsNode", messages_key="messages") 



graph.add_node(startAgent) 
graph.add_node(preprocessQuery) 
graph.add_node(rewriteQuery) 
graph.add_node(retrieveSyntax) 
graph.add_node(toolsNode)  
graph.add_node(evaluateNode)



graph.add_edge(START, "preprocessQuery")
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
    {"end": END, "retrieve": "retrieveSyntax"}
    
)

app = graph.compile(checkpointer) 
app.get_graph().draw_png("g.png")

response = app.invoke({"messages": [HumanMessage("write a hello world program for me please in cpp")]}, config)
print(response)



