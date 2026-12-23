# Harvey

Harvey is an AI coding agent built with LangChain, LangGraph, Pandas, NumPy, Sklearn and the Claude API

It searches the web for relevant documentation using the Tavily API, writes code to files, runs it, and uses the errors it gets back to fix its own mistakes.

## Features

* **Agent with tools:** reads files, writes files, appends to files, runs terminal commands, and queries past chats with SQL 
* **Live RAG:** searches the web with Tavily, then chunks, embeds and ranks the results for every question
* **Off-topic guardrail:** Claude checks each question and blocks anything that isn't about coding
* **Query rewriting:** a scikit-learn machine learning model (classifier) rates how clear the question is, and unclear questions are rewritten by the LLM
* **Human in the loop:** you approve or reject a rewritten question before Harvey uses it
* **Retrieval scoring:** the LLM scores how useful the retrieved information was, and the score is saved so weak results can be reviewed later
* **Short Term & Long Term Memory:** LangGraph's checkpointer keeps the current session, and Harvey can write its own SQL to search past sessions
* **Logging:** every answered question is saved to MySQL with its response, retrieved context and score

## How it works

![Harvey graph](workflow.png)

1. **isCodingRelated:** Claude classifies the question. Off-topic questions go to `offtopic` and stop there.
2. **preprocessQuery:** rates the quality of the user's query.
3. **rewriteQuery:** rewrites `poor` and `needs-work` queries (as decided by the machine learning model), then asks the user to approve the new rewritten version.
4. **retrieveSyntax:** turns the question into a search query, retrieves the most relevant chunks/pieces of information and provides them to the agent.
5. **startAgent:** Claude answers using the system prompt and the conversation so far, including the retrieved chunks.
6. **toolsNode:** runs any tools Claude asked for and sends the results back to `startAgent`. This repeats until no more tools are needed.
7. **evaluateNode:** scores the retrieved information from 1 to 100. The score is saved with the chat.
8. **saveChatData:** saves the chat to MySQL Database.

## RAG pipeline
1. **Search:** Tavily returns the top 3 pages with their text
2. **Chunk:** `RecursiveCharacterTextSplitter` splits pages into chunks
3. **Embed:** FastEmbed embeds the chunks and the query 
4. **Rank:** a NumPy dot product scores each chunk against the query, and the top 3 are returned
5. **Generate:** those three chunks are provided to the agent

## Classifiers

| Purpose | Model | Why |
|---|---|---|
| Is the question about coding? | Claude Haiku with structured output | A mistake blocks a real question, so it needs to understand intent |
| How clear is the question? | Gradient Boosting with `TfidfVectorizer`, trained on about 440 questions | A mistake only means an extra rewrite, so a fast local model is enough |


## Tools

| Tool | What it does |
|---|---|
| `readFile` | Reads the code in an existing file, so Harvey can debug or change it |
| `writeFile` | Writes code to a file |
| `appendFile` | Adds code to an existing file |
| `compileCode` | Runs a terminal command and reports success or the error |
| `checkPreviousChats` | Runs a SQL query written by Claude on the `harveyChats` table |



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

You need Python 3.11+, a running MySQL server, an [Anthropic](https://console.anthropic.com) API key and a [Tavily](https://app.tavily.com) API key.

1. Clone the repo and install the packages:

```
git clone https://github.com/kevinkairouz/Harvey.git
cd Harvey
pip install -r requirements.txt
```

2. Create the database and table in MySQL:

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

3. Create a `.env` file in the project folder. Harvey connects to MySQL as `root` on `localhost`:

```
anthropic_key=your-anthropic-key
tavily_key=your-tavily-key
db_password=your-mysql-root-password
```

4. Run Harvey:

```
python demo.py
```

The first question takes longer because FastEmbed downloads its embedding model.

> **Note:** Harvey can run terminal commands and write files without asking first, so run it in a folder and environment you trust.

## Project structure

```
├── agent.py                   # Graph, nodes, tools and routing
├── schema.py                  # Graph state and structured output schema
├── demo.py                    # Command line chat
├── requirements.txt           # Python packages
├── RAG/
│   ├── syntaxRAG.py           # Search, chunk, embed and rank
│   └── ragtype.py             # Search query schema
├── MLmodels/
│   ├── queryCodingRelated.py  # LLM off-topic check
│   ├── CodingRelatedType.py   # Structured output for the off-topic check
│   └── queryClassifier.py     # Question quality classifier
├── data/                      # Training data
└── workflow.png               # Diagram of the graph
```