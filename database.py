import sqlite3 as sql 

query = """
    create table if not exists queries(chat_id int primary key, harveyResponse text, userQuery text)
""" 

conn = sql.connect("chats")

cursor = conn.cursor()
c = cursor.execute(query)  

