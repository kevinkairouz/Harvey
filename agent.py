from langchain.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model 
from schema import HarveyState 
from langchain.tools import tool 
from langgraph.prebuilt import ToolNode  
from langgraph.graph import START, END, StateGraph 


 
prompt = "You are a helpful assistant named Harvey, (your name is Harvey) and you will help write code for us and debug our code"
def startAgent(state: HarveyState) -> HarveyState: 
    #future: insert into sqlite db 
    sysReponse = model.invoke(prompt) 
    harveyResponse = model.invoke(state["userQuery"])
    state["harvey_response"].append(harveyResponse) 
    return state 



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
model = init_chat_model(model="llama3.1", model_provider="ollama")  
model = model.bind_tools(allTools)




graph = StateGraph(HarveyState) 
graph.add_node(startAgent) 
createToolNode = ToolNode([createFile], name="createToolNode", messages_key="harvey_response") 
writeToolNode = ToolNode([writeFile], name="writeToolNode", messages_key="harvey_response") 
graph.add_node(writeToolNode)  
graph.add_node(createToolNode)
graph.add_edge(START, "startAgent") 
graph.add_edge("startAgent", "createToolNode") 
graph.add_edge("createToolNode", "writeToolNode") 
graph.add_edge("writeToolNode", END) 



agent = graph.compile() 

response = agent.invoke({"userQuery": [HumanMessage("make a python program where we ask a user for 3 numbers and we print out the smallest number")]})
