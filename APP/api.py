from fastapi import FastAPI  
from agent import subGraphResponse

app = FastAPI()

"""Make api here just post_request and get request 

POST to get a response from the agent and it will be from the SUBGRAPH 

GET to recieve FAQ of the model and its use cases and introduction welcome greeting
""" 
