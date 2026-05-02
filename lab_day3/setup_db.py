import sqlite3

conn = sqlite3.connect("library.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY,
    title TEXT,
    author TEXT,
    year INTEGER,
    genre TEXT,
    available INTEGER
)
""")

cursor.executemany("INSERT INTO books VALUES (?,?,?,?,?,?)", [
    (1, "Introduction to Machine Learning", "Ethan Hart", 2021, "AI", 0),
    (2, "Data Structures in Python", "Sara Miles", 2019, "CS", 0),
    (3, "Deep Learning Fundamentals", "James Tao", 2022, "AI", 1),
    (4, "Operating Systems Design", "Lisa Chen", 2020, "CS", 1),
])

conn.commit()
conn.close()
