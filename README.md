# langgraph-math-agent

A minimal agentic AI system built with **LangGraph** and **Gemini** that performs safe mathematical operations via tool calling. The agent uses a graph-based state machine to route between an LLM node and a tool execution node, with built-in loop protection and error handling.

---

## Features

- Safe math operations via authorized tools (`somma`, `differenza`)
- LangGraph state machine with conditional routing
- Input validation and unauthorized tool blocking
- Anti-loop protection with configurable max iterations
- Structured logging at every step

---

## Stack

| Component | Library |
|-----------|---------|
| Agent framework | `langgraph` |
| LLM | `langchain-google-genai` (Gemini 2.5 Flash Lite) |
| Tool binding | `langchain-core` |
| Env management | `python-dotenv` |

---

## Project Structure

```
langgraph-math-agent/
├── agente.py       # Main agent: graph, nodes, tools, and entrypoint
├── .env            # API keys (not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/VincenzoVillanova/langgraph-math-agent.git
   cd langgraph-math-agent
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Then add your Google API key to `.env`:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```

5. **Run the agent**
   ```bash
   python agente.py
   ```

---

## Usage

```
Inserisci un messaggio: fai la somma di 5 e 2
```

```
[HUMAN]
fai la somma di 5 e 2
--------------------
[AI]
  → Tool call: somma({'a': 5.0, 'b': 2.0})
(nessun contenuto testuale)
--------------------
[TOOL]
{"result": 7.0}
--------------------
[AI]
La somma di 5 e 2 è 7.
--------------------
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_ITERATIONS` | `5` | Max LLM/tool loop cycles before forced stop |
| `temperature` | `0.1` | LLM temperature (low = more deterministic) |

---

## Requirements

```
langchain-core
langchain-google-genai
langgraph
python-dotenv
```

Generate a `requirements.txt` with:
```bash
pip freeze > requirements.txt
```

---
