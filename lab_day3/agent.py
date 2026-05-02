import sqlite3
import json
import os
from duckduckgo_search import DDGS   # pip install duckduckgo-search
import anthropic

api_key = os.getenv("ANTHROPIC_API_KEY", "YOUR_API_KEY")
client = anthropic.Anthropic(api_key=api_key)

# ── Tool 1: Read local resource files ──────────────────────────────
def read_resource_file(filename: str) -> str:
    try:
        with open(filename, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"File '{filename}' not found."

# ── Tool 2: Search online ───────────────────────────────────────────
def search_online(query: str) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    if not results:
        return "No results found."
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
        for r in results
    )

# ── Tool 3: Query local SQLite database ────────────────────────────
def search_database(query: str) -> str:
    conn = sqlite3.connect("library.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM books WHERE title LIKE ? OR author LIKE ? OR genre LIKE ?",
        (f"%{query}%", f"%{query}%", f"%{query}%")
    )
    rows = cursor.fetchall()
    conn.close()
    if not rows:
        return "No matching records found in database."
    return "\n".join(
        f"ID:{r[0]} | {r[1]} by {r[2]} ({r[3]}) | Genre:{r[4]} | {'Available' if r[5] else 'Borrowed'}"
        for r in rows
    )

# ── Tool dispatcher ─────────────────────────────────────────────────
def run_tool(name, inputs):
    if name == "read_resource_file":
        return read_resource_file(inputs["filename"])
    elif name == "search_online":
        return search_online(inputs["query"])
    elif name == "search_database":
        return search_database(inputs["query"])
    return "Unknown tool."

# ── Tool schemas for Claude ─────────────────────────────────────────
tools = [
    {
        "name": "read_resource_file",
        "description": "Read a local resource file (books.txt or students.txt) to get library data.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the file to read (e.g., books.txt)"}
            },
            "required": ["filename"]
        }
    },
    {
        "name": "search_online",
        "description": "Search the internet for academic papers, book reviews, or any external information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query string"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "search_database",
        "description": "Search the local library database for books by title, author, or genre.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword to search in the database"}
            },
            "required": ["query"]
        }
    }
]

# ── System prompt ───────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are LibraryBot, an intelligent assistant for the University Library.
You help students find books, check availability, and discover research resources.

You have access to three tools — use ONLY the right tool for each need:

1. read_resource_file → Use when the student asks about borrowed books or
   student records (reads books.txt or students.txt).

2. search_database → Use when the student asks about book availability,
   author names, genres, or anything stored in the local library catalog.

3. search_online → Use ONLY when the question requires external information
   not found locally (e.g., recent publications, paper summaries, author bios).

Rules:
- Always try local tools (read_resource_file, search_database) BEFORE going online.
- Be concise, friendly, and academic in tone.
- If a book is borrowed, suggest similar available alternatives.
- Never guess — use your tools to verify facts.
"""

# ── Agentic loop ────────────────────────────────────────────────────
def run_agent(user_message: str):
    print(f"\n👤 Student: {user_message}\n")
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages
        )

        # Collect assistant message
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    print(f"🤖 LibraryBot: {block.text}")
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"🔧 Using tool: {block.name} | Input: {block.input}")
                    result = run_tool(block.name, block.input)
                    print(f"📦 Result: {result[:120]}...")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })
            messages.append({"role": "user", "content": tool_results})

# ── Test the agent ──────────────────────────────────────────────────
if __name__ == "__main__":
    run_agent("Is 'Deep Learning Fundamentals' available to borrow?")
    run_agent("Who borrowed Introduction to Machine Learning?")
    run_agent("Find me recent research papers about transformer models.")
