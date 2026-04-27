from unittest import result

import streamlit as st
import sqlite3
import hashlib
import re
import bcrypt
from langchain_ollama import ChatOllama
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, \
                              HumanMessagePromptTemplate, MessagesPlaceholder

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
 
DB_PATH        = "users.db"
OLLAMA_MODEL   = "llama3.2:1b"
OLLAMA_TIMEOUT = 120          # seconds before a request is abandoned
HISTORY_LIMIT  = 10           # number of past messages loaded into memory
MIN_USERNAME   = 3            # minimum username length
MIN_PASSWORD   = 6            # minimum password length
 


SYSTEM_PROMPT = """You are Aria, a helpful and friendly AI assistant.
You are concise, warm, and straight to the point.
You never mention DeepSeek, your model name, or your creators.
If asked who you are, say you are Aria, an AI assistant.
Always respond in plain conversational English."""
# ─────────────────────────────────────────────────────────────
# SECURITY LAYER
# ─────────────────────────────────────────────────────────────
 
def hash_password(plain: str) -> str:
    """
    Hash a plain-text password using bcrypt with an auto-generated salt.
 
    bcrypt is preferred over plain SHA-256 because:
      1. It automatically embeds a random salt (no rainbow-table attacks).
      2. Its work factor is intentionally slow, making brute-force hard.
 
    Returns:
        A UTF-8 decoded bcrypt hash string safe to store in the database.
    """
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()
 
 
def verify_password(plain: str, hashed: str) -> bool:
    """
    Securely compare a plain-text password against a stored bcrypt hash.
 
    Args:
        plain:  The password the user just typed.
        hashed: The bcrypt hash retrieved from the database.
 
    Returns:
        True if the password matches, False otherwise.
    """
    return bcrypt.checkpw(plain.encode(), hashed.encode())
 
 
# ─────────────────────────────────────────────────────────────
# DATABASE LAYER
# ─────────────────────────────────────────────────────────────
 
def init_db() -> None:
    """
    Create the SQLite database and required tables on first run.
 
    Tables:
        users    — stores username (PK) and bcrypt-hashed password.
        messages — stores per-user chat history with role and content.
                   `id` is auto-incremented; used to preserve insertion order.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    NOT NULL,
            role     TEXT    NOT NULL,   -- 'user' or 'assistant'
            content  TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()
 
 
def add_user(username: str, password: str) -> bool:
    """
    Register a new user with a hashed password.
 
    Returns:
        True  — user created successfully.
        False — username already exists (IntegrityError on PRIMARY KEY).
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO users VALUES (?, ?)", (username, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()
 
 
def verify_user(username: str, password: str) -> bool:
    """
    Look up a user and verify their password.
 
    Returns:
        True if the credentials are valid, False otherwise.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    conn.close()
 
    if row is None:
        return False
    return verify_password(password, row[0])
 
 
def save_message(username: str, role: str, content: str) -> None:
    """
    Persist a single chat turn to the database.
 
    Args:
        username: The logged-in user this message belongs to.
        role:     Either 'user' or 'assistant'.
        content:  The message text.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO messages (username, role, content) VALUES (?, ?, ?)",
            (username, role, content)
        )
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"Database error while saving message: {e}")
    finally:
        conn.close()
 
 
def load_recent_messages(username: str, limit: int = HISTORY_LIMIT) -> list[dict]:
    """
    Fetch the most recent `limit` messages for a user, in chronological order.
 
    The inner query selects the N newest rows (DESC), and the outer query
    re-sorts them oldest-first (ASC) so conversation order is correct.
    Both `id` and display columns must be in the inner SELECT so the outer
    ORDER BY can reference `id`.
 
    Args:
        username: The user whose history we're loading.
        limit:    Maximum number of messages to retrieve.
 
    Returns:
        A list of dicts: [{"role": "user"|"assistant", "content": "..."}]
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT role, content
        FROM (
            SELECT id, role, content
            FROM messages
            WHERE username = ?
            ORDER BY id DESC
            LIMIT ?
        ) AS recent
        ORDER BY id ASC
    """, (username, limit))
    rows = c.fetchall()
    conn.close()
    return [{"role": role, "content": content} for role, content in rows]
 
 
def delete_user_chat(username: str) -> None:
    """
    Permanently delete all stored messages for the given user.
 
    Called when the user confirms 'Delete All History' in the sidebar.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE username = ?", (username,))
    conn.commit()
    conn.close()
 
 
# ─────────────────────────────────────────────────────────────
# AI / LANGCHAIN LAYER
# ─────────────────────────────────────────────────────────────
 
def load_chain(username: str) -> tuple[ConversationChain | None, list[dict]]:
    """
    Build a LangChain ConversationChain pre-seeded with the user's history.
 
    Steps:
      1. Retrieve the last HISTORY_LIMIT messages from the database.
      2. Replay them into a ConversationBufferMemory so the LLM has context.
      3. Instantiate ChatOllama and wrap it in a ConversationChain.
 
    Returns:
        (chain, ui_messages) where:
          chain       — ready-to-use ConversationChain, or None on failure.
          ui_messages — list of message dicts to pre-populate the chat UI.
    """
    memory      = ConversationBufferMemory(return_messages=True)
    ui_messages = []
 
    try:
        history = load_recent_messages(username)
 
        for msg in history:
            if msg["role"] == "user":
                memory.chat_memory.add_user_message(msg["content"])
            else:
                memory.chat_memory.add_ai_message(msg["content"])
            ui_messages.append(msg)

        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),   # ← LangChain injects memory here
            HumanMessagePromptTemplate.from_template("{input}")
        ])
 
        llm   = ChatOllama(model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT)
        chain = ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)
        return chain, ui_messages
 
    except Exception as e:
        st.sidebar.error(f"⚠️ Could not connect to Ollama: {e}")
        return None, ui_messages
 

def clean_response(text: str) -> str:
    """
    Remove DeepSeek-R1's internal <think>...</think> reasoning block
    from the response before showing it to the user.
    """
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
 
# ─────────────────────────────────────────────────────────────
# UI LAYER
# ─────────────────────────────────────────────────────────────
 
def main() -> None:
    """
    Application entry point.
 
    Initialises the database, sets up core session-state flags, and
    routes the user to either the auth screen or the chat screen.
    """
    st.set_page_config(page_title="Secure AI Chat", layout="centered")
    init_db()
 
    # Initialise session-state keys that drive top-level routing
    st.session_state.setdefault("logged_in",      False)
    st.session_state.setdefault("confirm_delete", False)
 
    if not st.session_state.logged_in:
        show_auth_ui()
    else:
        show_chat_ui()
 
 
def show_auth_ui() -> None:
    """
    Render the login / registration form.
 
    Validates input length before hitting the database.
    On successful login the session state is updated and the app re-runs
    to transition directly to the chat UI.
    """
    st.title("AI Chat")
    mode = st.radio("Mode", ["Login", "Sign Up"], horizontal=True)
    user = st.text_input("Username")
    pw   = st.text_input("Password", type="password")
 
    if mode == "Sign Up":
        if st.button("Register", use_container_width=True):
            # --- Input validation ---
            if len(user.strip()) < MIN_USERNAME:
                st.error(f"Username must be at least {MIN_USERNAME} characters.")
            elif len(pw) < MIN_PASSWORD:
                st.error(f"Password must be at least {MIN_PASSWORD} characters.")
            elif add_user(user.strip(), pw):
                st.success("✅ Account created! Switch to Login.")
            else:
                st.error("Username already taken — choose another.")
 
    else:  # Login
        if st.button("Sign In", use_container_width=True):
            if verify_user(user.strip(), pw):
                st.session_state.logged_in = True
                st.session_state.username  = user.strip()
                st.rerun()
            else:
                st.error("Invalid username or password.")

def show_chat_ui() -> None:
    """
    Render the main chat interface for a logged-in user.
 
    On first load the LangChain chain is built and prior messages are
    restored from the database into session state so the UI shows history.
 
    Sidebar controls:
      - New Chat Session  — resets in-memory chain (DB history kept).
      - Delete All History — wipes the DB and resets the chain (with confirmation).
      - Logout            — clears all session state.
    """
    st.title(f"💬 Chatting as **{st.session_state.username}**")
 
    # ── First-load: restore chain + history from DB ──────────────────
    if "conversation" not in st.session_state:
        chain, history = load_chain(st.session_state.username)
        st.session_state.conversation = chain
        st.session_state.messages     = history   # restores UI on login


    # --- SIDEBAR CONTROLS ---
    with st.sidebar:
        st.header("⚙️ Controls")

        # New session: reset chain but leave DB intact
        if st.button("➕ New Chat Session", use_container_width=True):
            chain, _ = load_chain(st.session_state.username)
            st.session_state.conversation = chain
            st.session_state.messages     = []
            st.rerun()

        st.divider()
 
        # Delete history — two-step confirmation to avoid accidents
        if not st.session_state.confirm_delete:
            if st.button("🗑️ Delete All History", use_container_width=True):
                st.session_state.confirm_delete = True
                st.rerun()
        else:
            st.warning("This will permanently erase all your messages. Confirm?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Yes, delete", use_container_width=True):
                    delete_user_chat(st.session_state.username)
                    chain, _ = load_chain(st.session_state.username)
                    st.session_state.conversation   = chain
                    st.session_state.messages       = []
                    st.session_state.confirm_delete = False
                    st.rerun()
            with col2:
                if st.button("❌ Cancel", use_container_width=True):
                    st.session_state.confirm_delete = False
                    st.rerun()

        st.divider()


        # Clear all user-related state
        if st.button("Logout",  use_container_width=True):
            for key in ["logged_in", "username", "conversation", "messages", "confirm_delete"]:
                st.session_state.pop(key, None)
            st.rerun()

    # --- MESSAGES ---
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


    if prompt := st.chat_input("Ask anything..."):
            # Guard: show a clear error if Ollama failed to load
            if not st.session_state.conversation:
                st.error(
                    "⚠️ AI is unavailable. Make sure Ollama is running and "
                    f"the model `{OLLAMA_MODEL}` is pulled."
                )
                st.stop()
    
            # Display and persist the user turn
            with st.chat_message("user"):
                st.write(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            save_message(st.session_state.username, "user", prompt)

            # Generate and display the assistant turn
            with st.chat_message("assistant"):
                with st.spinner("Thin…"):
                    # invoke() returns a dict — extract the response string
                    result = st.session_state.conversation.invoke(prompt)
                    answer = clean_response(result.get("response", ""))
    
                if answer:
                    st.write(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    save_message(st.session_state.username, "assistant", answer)
                else:
                    st.warning("The model returned an empty response. Try again.")

if __name__ == "__main__":
    main()