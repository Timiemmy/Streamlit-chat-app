# ✨ Aria — Secure Local AI Chatbot

A multi-user AI chatbot built with **Streamlit**, **LangChain**, and **Ollama**.
Runs entirely on your machine — no API keys, no cloud costs, no data leaving your computer.

---

## Features

- **Multi-user auth** — register and log in with bcrypt-hashed passwords
- **Multiple chat sessions** — create, switch between, and delete sessions from the sidebar
- **Persistent history** — conversations survive app restarts (stored in SQLite)
- **Local LLM** — powered by Ollama running llama3.2 on your own hardware
- **Custom AI persona** — the assistant introduces itself as Aria, not as the underlying model

---

## Screenshots

```
┌─────────────────────────────────────────────────────────────┐
│  Sidebar                  │  Chat area                       │
│  ─────────────────────    │  ──────────────────────────────  │
│  username                 │  💬 Tell me about Python          │
│                           │                                   │
│  ➕ New Chat              │  User: Tell me about Python       │
│                           │  Aria: Python is a versatile...  │
│  Sessions                 │                                   │
│  ● Tell me about Python 🗑│  User: What about Django?        │
│    What is LangChain?   🗑│  Aria: Django is a web frame...  │
│    27 Apr, 10:01        🗑│                                   │
│  ─────────────────────    │  [ Message Aria…              ]  │
│  🚪 Logout               │                                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.10 or higher |
| Ollama | Latest |
| OS | Windows / macOS / Linux |

---

## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/Timiemmy/Streamlit-chat-app.git
```

### Step 2 — Installing and running the project


```bash
uv init
uv add -r requirements.txt
```



### Step 4 — Install Ollama

Ollama runs the AI model locally on your machine.

1. Go to [https://ollama.com](https://ollama.com) and download the installer for your OS.
2. Run the installer and follow the on-screen steps.
3. Verify Ollama is installed:

```bash
ollama --version
```

### Step 5 — Pull the AI model

```bash
ollama pull llama3.2:1b
```

> This downloads the llama3.2 model (~2 GB). You only need to do this once.
> Ollama must be running in the background before you start the app.
> On Windows and macOS it starts automatically after installation.
> On Linux, start it manually:
> ```bash
> ollama serve
> ```

---

## Running the App

Make sure your virtual environment is active, then run:

```bash
uv run streamlit run app.py
```

Streamlit will print a local URL in your terminal — open it in your browser:

```
  Local URL: http://localhost:8501
```

---

## First-Time Setup

1. Open the app in your browser.
2. Select **Sign Up**, enter a username (min 3 characters) and password (min 6 characters), and click **Register**.
3. Switch to **Login**, enter your credentials, and click **Sign In**.
4. You will land on a fresh chat session. Start typing to talk to Aria.

---

## How Sessions Work

| Action | Result |
|---|---|
| Click **➕ New Chat** | Creates a new empty session |
| Send first message | Session name updates to a preview of your message |
| Click a session name | Switches to that session and loads its history |
| Click 🗑 next to a session | Permanently deletes that session and all its messages |
| Click **🚪 Logout** | Clears all in-memory state and returns to the login screen |

Session history is stored in `users.db` (a SQLite file created automatically in the project folder on first run). Each user's sessions and messages are kept separate.

---

## Project Structure

```
chatbot/
│
├── app.py          ← Main application (all code lives here)
├── users.db        ← SQLite database (auto-created on first run)
├── README.md       ← This file
└── .venv/          ← Virtual environment (not committed to git)
```

---

## Configuration

All configurable values are in the constants block at the top of `app.py`:

```python
DB_PATH        = "users.db"     # path to the SQLite database file
OLLAMA_MODEL   = "llama3.2:1b"     # Ollama model to use
OLLAMA_TIMEOUT = 120            # seconds before a slow response times out
HISTORY_LIMIT  = 10             # how many past messages to send to the model
MIN_USERNAME   = 3              # minimum username length at registration
MIN_PASSWORD   = 6              # minimum password length at registration
```

To swap the AI model, change `OLLAMA_MODEL` to any model you have pulled with Ollama.
For example:

```python
OLLAMA_MODEL = "mistral"        # faster, good quality
OLLAMA_MODEL = "phi3:mini"      # lightest, fastest responses
OLLAMA_MODEL = "llama3.2"       # recommended default
```

To change the AI persona, edit the `SYSTEM_PROMPT` constant.

---

## Troubleshooting

**The app says "AI unavailable"**
Ollama is not running or the model is not pulled.
- Start Ollama (it runs as a background service on Windows/macOS).
- On Linux run `ollama serve` in a separate terminal.
- Pull the model: `ollama pull llama3.2`

**`ValueError: Invalid salt` on login**
Your account was created with an older version of the app that used SHA-256 hashing.
Delete `users.db` and register a new account:
```bash
del users.db      # Windows
rm users.db       # macOS / Linux
```

**`ModuleNotFoundError: No module named 'langchain'`**
Your virtual environment is not active, or dependencies were not installed.
```bash
# Activate the virtual environment first
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # macOS / Linux

# Then install
pip install streamlit langchain langchain-ollama bcrypt
```

**Responses are very slow**
- Make sure you are using `llama3.2` 
- Close other heavy applications to free up RAM.
- On machines without a GPU, responses take longer. phi3:mini is the fastest option.

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| AI memory + chain | LangChain |
| Local LLM runtime | Ollama |
| Database | SQLite (via Python `sqlite3`) |
| Password hashing | bcrypt |
| Language | Python 3.10+ |

---

## License

MIT — do whatever you like with this code.