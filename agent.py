from langchain.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model 
from schema import HarveyState 
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 
from dotenv import load_dotenv 
from database import fetchRecords, insertRecord 
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore 
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code show your work step by step and explain your process
""" 


def startAgent(state: HarveyState) -> HarveyState: 
    #future: insert into sqlite db 
    sysReponse = model.invoke(prompt) 
    harveyResponse = model.invoke(state["userQuery"])
    state["harvey_response"].append(harveyResponse) 
    return state 

#TODO: finish this tool
@tool 
def retrieveSyntax(query: str) -> list[Document]: 
    """Retrieves syntax to check syntax and concepts in cpp or python (will be updated for other langauges later)""" 
    return 

    ...

@tool 
def createFile(filename: str) -> str: 
    """Creates file with correct extension """
    with open(filename, "x") as file: 
        pass 
    return f"Successfully made file {filename}" 

@tool 
def writeFile(filename: str, code: str) -> str: 
    """Writes code to the correct file with correct extension 
        the code must be checked for readability, syntax, bugs, and checked before writing to file
    """ 
    with open(filename, "w") as file: 
        numChars = file.write(code) 
    return f"Successfully wrote to {filename}" 





allTools = [createFile, writeFile]
model = init_chat_model(model="qwen3.5:9b", model_provider="ollama") 

# model = init_chat_model(model="llama3.1", model_provider="ollama")  
# model = init_chat_model(model="google_genai:gemini-2.5-flash-lite")
model = model.bind_tools(allTools)




graph = StateGraph(HarveyState) 
graph.add_node(startAgent) 
createToolNode = ToolNode([createFile], name="createToolNode", messages_key="harvey_response") 
writeToolNode = ToolNode([writeFile], name="writeToolNode", messages_key="harvey_response") 
syntaxToolNode = ToolNode([])


graph.add_node(writeToolNode)  
graph.add_node(createToolNode)
graph.add_edge(START, "startAgent") 
 
graph.add_edge("startAgent", "createToolNode") 
graph.add_edge("createToolNode", "writeToolNode") 
graph.add_edge("writeToolNode", END) 
agent = graph.compile() 


def invokeAgent(query: str) -> str: 
    body = HarveyState({"userQuery": [HumanMessage(content=query)]})
    response = agent.invoke(body)
    lastResponse = response["harvey_response"][-1]
    return lastResponse

# print(invokeAgent("create a python file that prints hello there"))
