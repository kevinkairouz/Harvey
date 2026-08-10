from bs4 import BeautifulSoup 
import pypdf  
from pypdf import PdfReader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_core.documents import Document  
from langchain_ollama import OllamaEmbeddings  
from langchain.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


cpp_reader = PdfReader("../data/cppref.pdf")   
py_reader = PdfReader("../data/pyref.pdf")

py_syntax_text = ""
cpp_syntax_text = "" 

for page in cpp_reader.pages: 
    pageText = page.extract_text() 
    cpp_syntax_text += pageText 


for page in py_reader.pages: 
    pageText = page.extract_text() 
    py_syntax_text += pageText 


embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore(embeddings) 


def retrieve(query: str, numResults: int) -> list[Document]: 
    documents = [Document(py_syntax_text), Document(cpp_syntax_text)] 
    textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 
    splittedDocuments = textsplitter.split_documents(documents)
    vector_store.add_documents(splittedDocuments)
    L = vector_store.similarity_search(query, numResults)
    return L 








