from langchain.chat_models import init_chat_model 
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from typing_extensions import TypedDict, Annotated
import operator
from langchain.messages import HumanMessage, AIMessage 
from langchain_core.messages import BaseMessage


class State(TypedDict): 
    messages: Annotated[list[BaseMessage], operator.add]

checkpointer = InMemorySaver()

model = init_chat_model(model="llama3.1", model_provider="ollama") 
config = {"configurable": {"thread_id": "123"}} 



def response(state: State):  
    response = model.invoke(state["messages"])
    return {"messages": [response]}

g = StateGraph(State) 
g.add_node(response) 
g.add_edge(START, "response")
g.add_edge("response", END) 

app = g.compile(checkpointer) 

print(app.invoke({"messages": [HumanMessage("my name is Bob")]}, config=config)) 
print(app.invoke({"messages": [HumanMessage("what is my name")]}, config=config))