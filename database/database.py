import sqlite3 as sql  
# from dbresponse import DatabaseResponse
from database.dbresponse import DatabaseResponse
 

conn = sql.connect("chats.db")

cursor = conn.cursor()
# c = cursor.execute(query) 

def fetchRecords(query: str) -> list[tuple[int, str, str, str, float]]: 
    c = cursor.execute(query) 
    res = c.fetchall()
    return res


def insertRecord(harveyResponse: str, userQuery: str, retrievedInfo: str, helpfulness: float) -> DatabaseResponse: 
    try: 
        data = (harveyResponse, userQuery, retrievedInfo, helpfulness)
        cursor.execute("insert into harveyChats values (?, ?, ?, ?)", data) 
        conn.commit() 
        return DatabaseResponse(actionSuccess=True)
    except: 
        return DatabaseResponse(actionSuccess=False)









