from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
import pandas as pd 
import numpy as np 
from sklearn.model_selection import GridSearchCV

#TODO: finish classification model by making parameter grid and hyper-parameter tuning the model 
# and then use those params to make model and then finish the func and then import to agent to use for node 

df = pd.read_json("../data/coding_query_classification.json") 

# df = pd.read_json("data/coding_query_classification.json")  
param_grid = {}
print(df.info()) 
X = df["query"]
Y = df["label"]  

cv = CountVectorizer() 
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=42, stratify=Y)
X_train = cv.fit_transform(X_train) 
X_test = cv.transform(X_test) 
model = RandomForestClassifier() 
model.fit(X_train, Y_train) 
print(model.score(X_test, Y_test))






def codingClassification(query: str): 
    ...