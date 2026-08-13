from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal
from langchain.messages import HumanMessage, AIMessage 
import operator   
from pydantic import Field


class HarveyState(TypedDict): 
    userQuery: Annotated[list[HumanMessage], operator.add]  
    harvey_response: Annotated[list[AIMessage], operator.add]  

@dataclass
class AgentMorale: 
    queryQuality: Literal["poor", "needs-work", "acceptable", "good", "great"] 
    confidenceToComplete: int 

