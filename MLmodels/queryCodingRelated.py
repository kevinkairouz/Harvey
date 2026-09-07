from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd 
import numpy as np 
from sklearn.model_selection import GridSearchCV

# df = pd.read_csv("../data/coding_query_classification_dataset.csv")
df = pd.read_csv("data/coding_query_classification_dataset.csv") 
# print(df.info()) 
X = df["query"]
Y = df["label"] 
cv = CountVectorizer() 
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=42)
X_train = cv.fit_transform(X_train) 
X_test = cv.transform(X_test) 
model = RandomForestClassifier() 
model.fit(X_train, Y_train) 


def codingClassification(query: str) -> str: 
    transformedQuery = cv.transform([query]) 
    classification = model.predict(transformedQuery) 
    return classification[0] 


# print(codingClassification("What is the lowest calorie vegteable"))