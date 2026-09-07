from dataclasses import dataclass 
from typing_extensions import TypedDict, Annotated, List, Literal, Union, Sequence
from langchain.messages import HumanMessage, AIMessage
import operator   
from langchain_core.messages import BaseMessage
from pydantic import Field, BaseModel

class HarveyState(TypedDict): 
    messages: Annotated[list[Union[HumanMessage, AIMessage]], operator.add] 
    query_status: str 
    current_message: HumanMessage 
    retrieved_info: str 
    retrieved_info_quality: float 
    current_harvey_response: str 
    databaseTransaction: bool 
    codingRelated: bool 
    useLITEGRAPH: bool 

class qualityFormat(BaseModel): 
    retrieved_info_quality: float = Field(description="A score from 1.0-100.0 to rate the usefulness of the retrieved information with respect to mitigating hallucination") 


    
    



