from pydantic import BaseModel

class WebSearch(BaseModel): 
    search_query: str