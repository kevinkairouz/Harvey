from sklearn.ensemble import GradientBoostingClassifier 
import pandas as pd 
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import f1_score, classification_report 
from sklearn.model_selection import cross_validate 
from pandas import DataFrame


df = pd.read_csv("data/queryquality.csv")

queryClassifier = GradientBoostingClassifier(n_estimators=30)   

df: DataFrame = df[df["queryQuality"] != "off-topic"]
# print(df.groupby("queryQuality").count())




X = df["query"].to_numpy() 
Y = df["queryQuality"].to_numpy()
tf = TfidfVectorizer() 
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25,random_state=42)
X_train = tf.fit_transform(X_train) 
X_test = tf.transform(X_test) 
queryClassifier.fit(X_train, Y_train) 
preds = queryClassifier.predict(X_test) 

# print(classification_report(Y_test, preds)) 


# print(queryClassifier.score(X_test, Y_test))

def makeClassification(query: str) -> str: 
    transformed_query = tf.transform([query]) 
    return queryClassifier.predict(transformed_query) 

"""For testing the func"""
# response = makeClassification("hiii i need help")
# print(response[0])