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
from tavily import TavilyClient
import os 
import numpy as np 

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore(embeddings) 
documents: list[Document] = []
textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True) 

import os
import numpy as np
from fastembed import TextEmbedding
from tavily import TavilyClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

embedding_model = TextEmbedding()
textsplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

def retrieve(query: str) -> list[Document]:
    client = TavilyClient(os.getenv("tavily_key"))
    responses = client.search(query, search_depth="ultra-fast", max_results=3, include_raw_content=True)
    documents = []
    for response in responses["results"]:
        text = response["raw_content"]
        if not text:
            text = response["content"]
        documents.append(Document(page_content=text))
    if len(documents) == 0:
        return []
    chunks = textsplitter.split_documents(documents)
    texts = [chunk.page_content for chunk in chunks]
    embeddings = list(embedding_model.passage_embed(texts))
    query_embedding = next(iter(embedding_model.query_embed(query)))
    scores = np.dot(embeddings, query_embedding)
    sorted_scores = np.argsort(scores)[::-1]
    return [chunks[i] for i in sorted_scores[:3]]








