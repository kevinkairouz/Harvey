from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
import pandas as pd 
import numpy as np 
# df = pd.read_json("../data/coding_query_classification.json") 

df = pd.read_json("data/coding_query_classification.json") 
# print(df.groupby("label").count())


def codingClassification(query: str): 
    ...