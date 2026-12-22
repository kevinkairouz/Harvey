# Harvey

Harvey is an AI coding agent built with LangChain, LangGraph and the Claude API/Local Ollama model (switch to local branch)..

It searches the web for relevant documentation, writes code to files, runs it, and uses the errors it gets back to fix its own mistakes.

## Features

* **Agent with tools:** writes files, appends to files, runs terminal commands, and queries past chats with SQL
* **Live RAG:** searches the web with Tavily, then chunks, embeds and ranks the results for every question
* **Off-topic guardrail:** Claude checks each question with structured output and blocks anything that isn't about coding
* **Query rewriting:** a scikit-learn classifier rates how clear the question is, and unclear questions are rewritten by the LLM
* **Human in the loop:** you approve or reject a rewritten question before Harvey uses it
* **Retrieval scoring:** the LLM scores how useful the retrieved information was, and low scores trigger another search
* **Memory:** LangGraph's checkpointer keeps the current session, and Harvey can write its own SQL to search past sessions
* **Logging:** every answered question is saved to MySQL with its response, retrieved context and score

## How it works

![Harvey graph](g.png)

1. **isCodingRelated:** Claude classifies the question. Off-topic questions go to `offtopic` and stop there.
2. **preprocessQuery:** rates the quality of the question.
3. **rewriteQuery:** rewrites `poor` and `needs-work` questions, then asks the user to approve the new version.
4. **retrieveSyntax:** turns the question into a search query, retrieves the most relevant chunks and adds them to the conversation.
5. **startAgent:** Claude answers using the system prompt and the conversation so far, including the retrieved chunks.
6. **toolsNode:** runs any tools Claude asked for and sends the results back to `startAgent`. This repeats until no more tools are needed.
7. **evaluateNode:** scores the retrieved information from 1 to 100. A score of 50 or below searches again.
8. **saveChatData:** saves the chat to MySQL.

A recursion limit of 30 steps stops a question from running forever.

## RAG pipeline

1. **Search:** Tavily returns the top 3 pages with their text
2. **Chunk:** `RecursiveCharacterTextSplitter` splits pages into 1,000-character chunks with a 200-character overlap
3. **Embed:** FastEmbed (`bge-small-en-v1.5`) embeds the chunks and the query locally
4. **Rank:** a NumPy dot product scores each chunk against the query, and the top 3 are returned
5. **Generate:** those chunks are added to the conversation as a message for Claude

## Classifiers

| Purpose | Model | Why |
|---|---|---|
| Is the question about coding? | Claude Haiku with structured output | A mistake blocks a real question, so it needs to understand intent |
| How clear is the question? | Gradient Boosting with `TfidfVectorizer`, trained on 604 questions | A mistake only means an extra rewrite, so a fast local model is enough |

The coding check was originally a Random Forest. It scored well on its own dataset but often misjudged everyday questions, so it was replaced with an LLM.

## Tools

| Tool | What it does |
|---|---|
| `writeFile` | Writes code to a new file |
| `appendFile` | Adds code to an existing file |
| `compileCode` | Runs a terminal command and reports success or the error |
| `checkPreviousChats` | Runs a SQL query written by Claude on the `harveyChats` table |

> **Note:** `compileCode` runs commands on your machine without asking first. Only run Harvey in a folder and environment you trust.

## Tech stack

| Layer | Technology |
|---|---|
| Agent | LangGraph, LangChain |
| LLM | Claude API (Claude Haiku) |
| Web search | Tavily |
| Embeddings | FastEmbed |
| Machine learning and data | scikit-learn, pandas, NumPy |
| Database | MySQL |

## Setup

You need Python 3.10+, a running MySQL server, [Graphviz](https://graphviz.org) (used to draw `g.png`), an [Anthropic](https://console.anthropic.com) API key and a [Tavily](https://app.tavily.com) API key.

```
pip install langchain langchain-core langchain-anthropic langchain-text-splitters langgraph tavily-python fastembed scikit-learn pandas numpy pydantic python-dotenv pygraphviz mysql-connector-python
```

Create a `.env` file in the project folder:

```
anthropic_key=your-key
tavily_key=your-key
db_password=your-mysql-root-password
```

Create the database:

```sql
CREATE DATABASE Harvey;
USE Harvey;

CREATE TABLE harveyChats (
    chat_id INT PRIMARY KEY AUTO_INCREMENT,
    harveyResponse TEXT,
    user_query TEXT,
    retrieved_info TEXT,
    info_helpfulness FLOAT
);
```

## Usage

```
python demo.py
```

```
Query: Please write a file called hello world in python that prints hello world to the console
TOOL: writeFile {'filename': 'hello_world.py', ...}
TOOL: compileCode {'command': 'python hello_world.py'}
TOOL: compileCode {'command': 'python3 hello_world.py'}
```

In this run, `python` wasn't available, so Harvey read the error and tried `python3` instead. Enter `q` to exit.

## Project structure

```
├── agent.py                   # Graph, nodes, tools and routing
├── schema.py                  # Graph state and structured output schema
├── demo.py                    # Command line chat
├── RAG/
│   ├── syntaxRAG.py           # Search, chunk, embed and rank
│   └── ragtype.py             # Search query schema
├── MLmodels/
│   ├── queryCodingRelated.py  # LLM off-topic check
│   ├── CodingRelatedType.py   # Structured output for the off-topic check
│   └── queryClassifier.py     # Question quality classifier
├── data/                      # Training data
└── g.png                      # Diagram of the graph
```
