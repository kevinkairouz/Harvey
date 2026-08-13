from langchain.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model 
from schema import HarveyState 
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
before writing any code you will check for syntax and use the checkSyntaxTool

""" 


def startAgent(state: HarveyState) -> HarveyState: 
    #future: insert into sqlite db 
    sysReponse = model.invoke(prompt) 
    state["harvey_response"].append(sysReponse) 
    harveyResponse = model.invoke(state["userQuery"])
    state["harvey_response"].append(harveyResponse) 
    return state
     

@tool 
def retrieveSyntax(query: str, numberOfSources: int | None = 5) -> list[Document]: 
    """Retrieves information to check syntax and concepts, in the query include the correct programming language
    returns a string of the syntax content which should be referenced when writing to a file 
    
    """
    documents = retrieve(query) 
    return documents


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





allTools = [createFile, writeFile, retrieveSyntax]
# model = init_chat_model(model="qwen3.5:9b", model_provider="ollama") 

model = init_chat_model(model="llama3.1", model_provider="ollama")  
# model = init_chat_model(model="google_genai:gemini-2.5-flash-lite")
model = model.bind_tools(allTools)
createTool = ToolNode([createFile, writeFile, retrieveSyntax], name="createTool", messages_key="harvey_response") 


graph = StateGraph(HarveyState) 
graph.add_node(startAgent) 
graph.add_node(createTool) 



graph.add_edge(START, "startAgent") 
graph.add_edge("startAgent", "createTool") 
graph.add_edge("createTool", END) 

agent = graph.compile()  
# agent.get_graph().draw_png("g.png")
agent_response = agent.invoke({"userQuery": [HumanMessage("make a cpp file that prints hello world to console")]})
print(agent_response)

# for the retrieve invoke the model so it picks it up and it adds to the memory 