import sqlite3 as sql  

#TODO 
"""
Rewrite the database and make the schema as follows 

create table harveyChats(
chatid int primary key auto_increment, 
harveyResponse text, 
user_query text, 
retrievedInfo text, 
mitigation float or int)
"""

query = """
    create table if not exists queries(chat_id int AUTO_INCREMENT primary key, harveyResponse text, userQuery text)
""" 

conn = sql.connect("chats.db")

cursor = conn.cursor()
c = cursor.execute(query) 

def fetchRecords(query: str) -> list[tuple[int, str, str]]: 
    c = cursor.execute(query) 
    res = c.fetchall()
    return res


def insertRecord(chat_id: int, harveyResponse: str, userQuery: str) -> bool: 
    data = (chat_id, harveyResponse, userQuery)
    cursor.execute("insert into queries values (?, ?, ?)", data) 
    conn.commit() 
    return True 










