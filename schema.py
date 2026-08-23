from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal, Union, Sequence
from langchain.messages import HumanMessage, AIMessage, 
import operator   
from langchain_core.messages import BaseMessage


class HarveyState(TypedDict): 
    messages: Annotated[list[Union[HumanMessage, AIMessage]], operator.add] 
    query_status: str 
    current_message: HumanMessage 
    retrieved_info: str


