from sklearn.ensemble import GradientBoostingClassifier 
import pandas as pd 
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from pandas import DataFrame


df = pd.read_csv("data/queryquality.csv")
queryClassifier = GradientBoostingClassifier(n_estimators=30)   
df: DataFrame = df[df["queryQuality"] != "off-topic"]
X = df["query"].to_numpy() 
Y = df["queryQuality"].to_numpy()
tf = TfidfVectorizer() 
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25,random_state=42)
X_train = tf.fit_transform(X_train) 
X_test = tf.transform(X_test) 
queryClassifier.fit(X_train, Y_train) 


def makeClassification(query: str) -> str: 
    transformed_query = tf.transform([query]) 
    return queryClassifier.predict(transformed_query) 

