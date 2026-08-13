from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal
from langchain.messages import HumanMessage, AIMessage 
import operator   
from pydantic import Field 
from langchain_core.messages import BaseMessage


class HarveyState(TypedDict): 
    messages: Annotated[list[BaseMessage], operator.add]  

class AgentMorale(TypedDict): 
    queryQuality: Literal["poor", "needs-work", "acceptable", "good", "great"] 

