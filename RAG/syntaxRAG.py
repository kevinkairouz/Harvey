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
from RAG.ragtype import WebSearch 
# from ragtype import WebSearch
# from langchain_community.document_loaders import WebBaseLoader 
 
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore(embeddings) 
# header = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
search_engine = DDGS()
documents: list[Document] = []
textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 

def retrieve(query: str) -> list[Document]: 
    responses = search_engine.text(query, max_results = 3) 
    for response in responses: 
        url = response["href"] 
        webResponse = requests.get(url)
        parser = BeautifulSoup(webResponse.text, "html.parser") 
        doc = Document(page_content=parser.get_text(separator=" ", strip=True)) 
        documents.append(doc) 
    splittedDocs = textsplitter.split_documents(documents) 
    vector_store.add_documents(splittedDocs) 
    results = vector_store.similarity_search(query, 3) 
    return results 









