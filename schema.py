from typing_extensions import TypedDict, Annotated, List, Literal, Union, Sequence
from langchain.messages import HumanMessage, AIMessage
import operator   
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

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
    retrieved_info_quality: float = Field("A numerical score that indicates how helpful/relevant was the information from our RAG system that ranges from 1-100")


    
    



