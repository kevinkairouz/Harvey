from ddgs import DDGS

search_engine = DDGS()

response = search_engine.text("How to print to the console in python")
print(response[0])