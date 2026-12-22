from agent import getResponse 

print("Hi there, I'm Harvey your personal coding assitant (enter q to exit)")
while True: 
    query = input("Query: ") 
    if query == "q" or query.strip() == "q": 
        break 
    harveyResponse = getResponse(query) 
    print("=============================") 
    print("Harvey Response") 
    print(harveyResponse.get("current_harvey_response"))
    print("=============================")
