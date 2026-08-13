from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal
from langchain.messages import HumanMessage, AIMessage 
import operator 


class HarveyState(TypedDict): 
    userQuery: Annotated[list[HumanMessage], operator.add]  
    harvey_response: Annotated[list[AIMessage], operator.add]  

@dataclass
class AgentMorale: 
     
    query_quality: Literal["very-poor", ""] 
    confidenceToComplete: int

