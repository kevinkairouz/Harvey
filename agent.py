from langchain.messages import HumanMessage, AIMessage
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

load_dotenv()


 
prompt = """
You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code show your work step by step and explain your process
""" 


def getQuery(state: HarveyState) -> dict: 
    currentMessage = state["userQuery"] 
    return {}

def preprocessQuery(state: HarveyState) -> str: 
    response = measureModel.invoke(state["userQuery"][-1])
    if response["queryQuality"] == "poor" or response["queryQuality"] == "needs-work": 
        return "rewrite"
    else: 
        return "start"







model = init_chat_model(model="llama3.1", model_provider="ollama")  
measureModel = model.with_structured_output(AgentMorale)

print(measureModel.invoke("help me fix thing"))