from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal, Union, Sequence
from langchain.messages import HumanMessage, AIMessage 
import operator   
from pydantic import Field 
from langchain_core.messages import BaseMessage


class HarveyState(TypedDict): 
    messages: Annotated[list[Union[HumanMessage, AIMessage]], operator.add]  

class AgentMorale(TypedDict): 
    queryQuality: Literal["poor", "needsWork", "minorErrors", "confusing", "acceptable", "good", "great"] 

