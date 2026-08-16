from bs4 import BeautifulSoup 
import pypdf  
from pypdf import PdfReader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_core.documents import Document  
from langchain_ollama import OllamaEmbeddings  
from langchain.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
import requests  
from ddgs import DDGS




embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore(embeddings) 


search_engine = DDGS()

urls = [] 

documents: list[Document] = []
textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 


def retrieve(query: str, k: int = 10) -> list[Document]: 
    responses = search_engine.text(query, max_results = k) 
    for response in responses: 
        url = response["href"] 
        webResponse = requests.get(url)
        parser = BeautifulSoup(webResponse.text, "html.parser") 
        doc = Document(page_content=parser.get_text()) 
        documents.append(doc) 
    splittedDocs = textsplitter.split_documents(documents) 
    vector_store.add_documents(splittedDocs) 
    results = vector_store.similarity_search(query, k) 
    return results
        




# textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 
# splittedDocuments = textsplitter.split_documents(documents)
# vector_store.add_documents(splittedDocuments) 



# def retrieve(query: str, k: int = 5) -> list[Document]: 
#     L = vector_store.similarity_search(query, k)
#     return L 





