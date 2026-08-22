from langchain.chat_models import init_chat_model 
plainModel = init_chat_model(model="qwen3:8b", model_provider="ollama")

print(plainModel.invoke("Hi how are u"))