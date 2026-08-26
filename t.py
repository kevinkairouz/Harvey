from langchain.chat_models import init_chat_model 
from schema import qualityFormat
plainModel = init_chat_model(model="qwen3:8b", model_provider="ollama").with_structured_output(qualityFormat) 
res = plainModel.invoke("Give me a number in between 1 and 5") 
print(res.retrieved_info_quality) 
print(type(res))

"""File is for testing purposes"""
