from bs4 import BeautifulSoup 
import pypdf  
from pypdf import PdfReader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_core.documents import Document  
from langchain_ollama import OllamaEmbeddings  
from langchain.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
import requests


# cpp_reader = PdfReader("data/cppref.pdf")   
# py_reader = PdfReader("data/pyref.pdf")
# cpp_reader = PdfReader("../data/cppref.pdf")   
# py_reader = PdfReader("../data/pyref.pdf")


py_syntax_text = ""
cpp_syntax_text = "" 

# for page in cpp_reader.pages: 
#     pageText = page.extract_text() 
#     cpp_syntax_text += pageText 


# for page in py_reader.pages: 
#     pageText = page.extract_text() 
#     py_syntax_text += pageText 


embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore(embeddings) 

cpp_url = "https://www.codecademy.com/learn/c-plus-plus-for-programmers/modules/basic-syntax-in-cpp/cheatsheet" 
py_url = "https://www.codecademy.com/learn/introduction-to-python-dvp/modules/python-syntax-dvp/cheatsheet" 

urls = [cpp_url, py_url] 
documents: list[Document] = []

for url in urls: 
    response = requests.get(url)
    parser = BeautifulSoup(response.text, "html.parser")
    doc = Document(page_content=parser.get_text()) 
    documents.append(doc)

textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 
splittedDocuments = textsplitter.split_documents(documents)
vector_store.add_documents(splittedDocuments) 



def retrieve(query: str, k: int = 5) -> list[Document]: 
    L = vector_store.similarity_search(query, k)
    return L 





