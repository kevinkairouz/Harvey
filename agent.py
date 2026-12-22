from langchain.messages import HumanMessage, AIMessage 
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langgraph.types import RetryPolicy
from langchain.chat_models import init_chat_model 
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 
from dotenv import load_dotenv 
from langchain_ollama import OllamaEmbeddings 
from langchain_anthropic import ChatAnthropic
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
import uuid 
from MLmodels.queryCodingRelated import classifyIntent 
from MLmodels.CodingRelatedType import CodingRelatedType
import os 
import mysql.connector as sql


load_dotenv()
config = {"configurable": {"thread_id": "123"}, "recursion_limit": 30}
checkpointer = InMemorySaver() 


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) 
and you will help write code for us and debug our code 
internally before you write any code think about your work and analyze and reason 
step by step interally before you provide any output 
"""







def isCodingRelated(state: HarveyState) -> dict: 
    """Make another model in sklearn to see if it is coding-related 
    this is used to add guardrails

    and then add it to the state the result and then routing where if it is coding related 
    we go to pre-process query and else then we jump straight to end with a message saying 
    the task is not coding related therefore we cannot help you, and we can make that the AI message by filling that
    in the state and we can have where we fill that as a node itself that jumps to end
    
    """ 
    classification = classifyIntent(state["current_message"].content) 
    if classification == True: 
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
    newQuery = plainModel.invoke([sys])
    return {"messages": [HumanMessage(newQuery.text)]}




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
    instructions = prompt + "Use this retrieved information if it helps: " + state["retrieved_info"]
    response = model.invoke([SystemMessage(prompt)] + state["messages"])    
    for call in response.tool_calls:
        print("TOOL:", call["name"], call["args"])
    return {"messages": [response], "current_harvey_response": response.text}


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
def readFile(filename: str) -> str: 
    """
    Reads a file with the correct extension (.py, .java, .cpp, .js, .html) 
    Args: 
    - filename: str 

    Return type (str) 
    - returns file.read() which is the str in the file (code) 
    
    """ 
    with open(file=filename, mode="r") as file:  
        return file.read()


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
    return {"retrieved_info": information, "messages": [HumanMessage("Use this retrieved information if it helps: " + information)]}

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
    terminalResponse = subprocess.run(command, shell=True, capture_output=True, text=True)    
    if terminalResponse.returncode == 0: 
        return f"The code has compiled successfuly"
    else: 
        return f"There was an error when compiling the code: {terminalResponse.stderr}"


def evaluateNode(state: HarveyState) -> HarveyState: 
    prompt = f"Rate the usefulness of the following information with respect to the current task: {state['retrieved_info']}" 
    userPrompt = HumanMessage(content=prompt)
    retrievedQuality = evaluationModel.invoke([userPrompt]) 
    print(f"The Quality of the retrieved info was {retrievedQuality.retrieved_info_quality}")
    return {"retrieved_info_quality": retrievedQuality.retrieved_info_quality} 


def confidenceRouter(state: HarveyState) -> str: 
    if state["retrieved_info_quality"] > 50: 
        return "save" 
    else: 
        return "retrieve"


def saveChatData(state: HarveyState) -> dict: 
    userQuery = state["current_message"].content 
    harveyResponse = state["current_harvey_response"] 
    retrievedInfo = state["retrieved_info"] 
    helpfulness = state["retrieved_info_quality"] 
    data = (harveyResponse, userQuery, retrievedInfo, helpfulness)
    conn = sql.connect(user="root", password=os.getenv("db_password"), host="localhost", database="Harvey")
    cursor = conn.cursor() 
    cursor.execute("insert into harveyChats (harveyResponse, user_query, retrieved_info, info_helpfulness) values (%s, %s, %s, %s)", data) 
    conn.commit()
    return {"databaseTransaction": True}


@tool
def checkPreviousChats(query: str) -> str:
    """Queries the Database for previous chats

    ***IMPORTANT***: Queries a MySQL database THIS IS A MYSQL DATABASE
    
    SCHEMA OF harveyChats table: 
        chat_id int primary key auto_increment
        harveyResponse: text, 
        user_query text, 
        retrieved_Info text, 
        info_helpfulness float

    Args: 
    - query (SQL query for Database)

    Return: 
    - String f'You have queried the harveyChats table and the query has retrieved the following results {records}'
    
    """
    conn = sql.connect(user="root", password=os.getenv("db_password"), host="localhost", database="Harvey")
    cursor = conn.cursor() 
    cursor.execute(query) 
    results = cursor.fetchall() 
    return f"You have successfully queried harveyChats table and retrieved the following results {results}"



model = ChatAnthropic(model_name="claude-haiku-5-5", api_key=os.getenv("anthropic_key")).bind_tools([compileCode, appendFile, writeFile, checkPreviousChats, readFile])  
plainModel = ChatAnthropic(model_name="claude-haiku-5-5", api_key=os.getenv("anthropic_key"))
evaluationModel = ChatAnthropic(model_name="claude-haiku-5-5", api_key=os.getenv("anthropic_key")).with_structured_output(qualityFormat)
searchQueryModel = ChatAnthropic(model_name="claude-haiku-5-5", api_key=os.getenv("anthropic_key")).with_structured_output(WebSearch)

# model = init_chat_model(model="qwen3:8b", model_provider="ollama").bind_tools([compileCode, appendFile, writeFile, checkPreviousChats])  
# plainModel = init_chat_model(model="qwen3:8b", model_provider="ollama") 
# evaluationModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(qualityFormat)
# searchQueryModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(WebSearch)
graph = StateGraph(HarveyState)  
toolsNode = ToolNode([compileCode, appendFile, writeFile, checkPreviousChats, readFile], name="toolsNode", messages_key="messages", handle_tool_errors=True) 

graph.add_node(isCodingRelated) 
graph.add_node(offtopic) 
graph.add_node(startAgent, retry_policy=RetryPolicy(max_attempts=3, initial_interval=1.0)) 
graph.add_node(preprocessQuery) 
graph.add_node(rewriteQuery) 
graph.add_node(retrieveSyntax) 
graph.add_node(toolsNode)  
graph.add_node(evaluateNode) 
graph.add_node(saveChatData) 
graph.add_edge(START, "isCodingRelated")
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
app.get_graph().draw_png("workflow.png")


def getResponse(query: str):
    response = app.invoke({"messages": [HumanMessage(query)], "current_message": HumanMessage(query)}, config)
    return response





