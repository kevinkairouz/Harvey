from langchain_anthropic import ChatAnthropic 
import os 
from MLmodels.CodingRelatedType import CodingRelatedType 
from langchain.agents import create_agent 
from langchain_anthropic import ChatAnthropic 
from langchain.messages import SystemMessage 
from dotenv import load_dotenv 

load_dotenv()

agent = create_agent(
    ChatAnthropic(model_name="claude-haiku-5-5", api_key=os.getenv("anthropic_key")), 
    system_prompt=SystemMessage(
       """
        You are a kind and helpful assistant who will classify queries for us and determine if they are
        coding related or not, because if it is not related to coding/programming we cannot help them
        When making a decision reason to that decision step by step to conclude to a final classification
        """
    ),  
    response_format=CodingRelatedType
) 

def classifyIntent(user_query: str) -> bool: 
    decision = agent.invoke({"messages": [{"role": "user", "content": user_query}]}) 
    decision = decision.get("structured_response") 
    return decision.isCodingRelated



