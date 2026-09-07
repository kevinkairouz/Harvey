from fastapi import FastAPI  
from agent import subGraphResponse 
from query import Query

app = FastAPI()

"""Make api here just post_request and get request 

POST to get a response from the agent and it will be from the SUBGRAPH 

GET to recieve FAQ of the model and its use cases and introduction welcome greeting 
""" 

@app.get("/") 
async def greetingFAQ(): 
    return {
        "message": "GREETINGS WELCOME TO HARVEY - YOUR CODING ASSISTANT",
        "FAQ": 
        """ 
        Q: "What is Harvey"
        A: "Harvey is an AI Coding assistant used to help students learn computer science concepts and to 
        debug any code" 

        Q: "What are Harvey's capabilities" 
        A: "I am able to write code, fix bugs, answer any computer science questions to help your understanding!" 

        Q: "Can you do anything" 
        A: "Unfortunately, I am limited to coding as I will not be able to assist with any non-coding questions
        I am tailored to helping you tackle whatever comes your way in the terminal!" 

        Q: "How were you built" 
        A: "I was built using open weights and langgraph in python! however, in future updates I will be trained and fine tuned to become stronger 
        therefore I can assist you in your hardest problems and projects" 

        Q: "What are future Harvey Updates": 
        A: "Soon will be a Harvey from stratch 1-2b parameters in pytorch so I can generate code even faster 
        as well as fine tuned variations of me and open weights designed to help for your other needs" 

        Q: "Do you store my data?: 
        A: "Unlike most models I do not store your data and use it for training, the data I store is only for memory purpose 
        and is serverless therefore everything you type is secure and safe" 

        Q: "What is the format of the request sent in order to get a response" 
        A: {
            message: string
        }

        returns {"harvey_response": stringp}
        
        """


    
    } 

@app.post("/response") 
async def harveyResponse(query: Query): 
    response = subGraphResponse(query) 
    return {"harveyResponse": response["current_harvey_response"]}

