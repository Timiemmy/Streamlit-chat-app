import streamlit as st
import sqlite3
import re
import bcrypt
from datetime import datetime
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
OLLAMA_TIMEOUT = 120          # seconds before a request times out
HISTORY_LIMIT  = 10           # messages loaded into LangChain memory per session
MIN_USERNAME   = 3
MIN_PASSWORD   = 6

SYSTEM_PROMPT = """You are Aria, a helpful and friendly AI assistant.
You are concise, warm, and get straight to the point.
You never mention your underlying model name or who created you.
If asked who you are, say you are Aria, an AI assistant.
Always respond in plain conversational English."""


# ─────────────────────────────────────────────────────────────
# SECURITY LAYER
# ─────────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    """
    Hash a plain-text password with bcrypt and a random salt.

    bcrypt is preferred over SHA-256 because:
      1. It automatically embeds a random salt, defeating rainbow-table attacks.
      2. Its work factor is intentionally slow, making brute-force hard.

    Returns:
        A UTF-8 decoded bcrypt hash string safe to store in the database.
    """
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    """
    Securely compare a plain-text password against a stored bcrypt hash.

    Also handles legacy SHA-256 hashes (from old data) by detecting them
    via the absence of the '$2b$' bcrypt prefix.

    Args:
        plain:  The password the user just typed.
        hashed: The hash retrieved from the database.

    Returns:
        True if the password matches, False otherwise.
    """
    if not hashed.startswith("$2b$"):
        # Legacy SHA-256 fallback — upgrade happens inside verify_user()
        import hashlib
        return hashlib.sha256(plain.encode()).hexdigest() == hashed
    return bcrypt.checkpw(plain.encode(), hashed.encode())


# ─────────────────────────────────────────────────────────────
# DATABASE LAYER
# ─────────────────────────────────────────────────────────────

def init_db() -> None:
    """
    Create all required SQLite tables on first run (idempotent).

    Schema:
        users    — username (PK) + bcrypt password hash.
        sessions — one row per named chat session; name updates to the
                   user's first message for a meaningful sidebar preview.
        messages — chat turns linked to a session via session_id (FK).
                   ON DELETE CASCADE means deleting a session also
                   deletes all its messages automatically.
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
        CREATE TABLE IF NOT EXISTS sessions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT    NOT NULL,
            name       TEXT    NOT NULL,
            created_at TEXT    NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            username   TEXT    NOT NULL,
            role       TEXT    NOT NULL,
            content    TEXT    NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()


# ── User management ───────────────────────────────────────────

def add_user(username: str, password: str) -> bool:
    """
    Register a new user. Returns False if the username is already taken.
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
    Verify credentials. Silently upgrades legacy SHA-256 hashes to bcrypt
    on first successful login (lazy migration pattern).
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    conn.close()

    if row is None:
        return False

    hashed = row[0]
    if not verify_password(password, hashed):
        return False

    # Upgrade legacy hash to bcrypt on successful login
    if not hashed.startswith("$2b$"):
        new_hash = hash_password(password)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE users SET password = ? WHERE username = ?", (new_hash, username))
        conn.commit()
        conn.close()

    return True


# ── Session management ────────────────────────────────────────

def create_session(username: str) -> int:
    """
    Create a new named chat session for the user.

    The session is named with the current timestamp initially.
    After the user sends their first message the name is updated to a
    40-character preview of that message via rename_session().

    Returns:
        The integer ID of the newly created session row.
    """
    name = datetime.now().strftime("%d %b, %H:%M")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (username, name, created_at) VALUES (?, ?, ?)",
        (username, name, datetime.now().isoformat())
    )
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    return session_id


def get_user_sessions(username: str) -> list[dict]:
    """
    Fetch all sessions for a user, newest first.

    Returns:
        List of dicts: [{"id": int, "name": str, "created_at": str}]
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT id, name, created_at
        FROM sessions
        WHERE username = ?
        ORDER BY id DESC
    """, (username,))
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "created_at": r[2]} for r in rows]


def rename_session(session_id: int, name: str) -> None:
    """
    Update the display name of a session.

    Called automatically after the user's first message to set a
    meaningful preview instead of the default timestamp name.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE sessions SET name = ? WHERE id = ?", (name, session_id))
    conn.commit()
    conn.close()


def delete_session(session_id: int) -> None:
    """
    Delete a session and cascade-delete all its messages.

    SQLite requires PRAGMA foreign_keys = ON per connection to honour
    the ON DELETE CASCADE constraint defined in init_db().
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    c = conn.cursor()
    c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()


# ── Message management ────────────────────────────────────────

def save_message(session_id: int, username: str, role: str, content: str) -> None:
    """
    Persist a single chat turn to the messages table.

    Args:
        session_id: The session this message belongs to.
        username:   The logged-in user (denormalised for quick per-user queries).
        role:       'user' or 'assistant'.
        content:    The message text.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO messages (session_id, username, role, content) VALUES (?, ?, ?, ?)",
            (session_id, username, role, content)
        )
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"Database error while saving message: {e}")
    finally:
        conn.close()


def load_recent_messages(session_id: int, limit: int = HISTORY_LIMIT) -> list[dict]:
    """
    Fetch the most recent `limit` messages for a session, chronologically.

    The inner query grabs the N newest rows (DESC); the outer query
    re-sorts them oldest-first (ASC) so the conversation reads correctly.
    Both `id` and display columns must be in the inner SELECT so the
    outer ORDER BY can reference `id`.

    Returns:
        [{"role": "user"|"assistant", "content": "..."}]
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT role, content
        FROM (
            SELECT id, role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        ) AS recent
        ORDER BY id ASC
    """, (session_id, limit))
    rows = c.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


# ─────────────────────────────────────────────────────────────
# AI / LANGCHAIN LAYER
# ─────────────────────────────────────────────────────────────

def clean_response(text: str) -> str:
    """
    Strip DeepSeek-R1-style <think>...</think> reasoning blocks.

    Not needed for llama3.2 but kept as a safety net if the model is
    ever swapped back to a reasoning model.
    """
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def load_chain(session_id: int) -> tuple[ConversationChain | None, list[dict]]:
    """
    Build a LangChain ConversationChain pre-seeded with a session's history.

    Steps:
      1. Load the last HISTORY_LIMIT messages for this session from SQLite.
      2. Replay them into ConversationBufferMemory for LLM context.
      3. Build a ChatPromptTemplate with the custom system persona.
      4. Return the ready chain and the UI message list.

    Args:
        session_id: The session whose history to load.

    Returns:
        (chain, ui_messages) — chain is None if Ollama is unreachable.
    """
    memory      = ConversationBufferMemory(return_messages=True)
    ui_messages = []

    try:
        history = load_recent_messages(session_id)
        for msg in history:
            if msg["role"] == "user":
                memory.chat_memory.add_user_message(msg["content"])
            else:
                memory.chat_memory.add_ai_message(msg["content"])
            ui_messages.append(msg)

        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{input}"),
        ])

        llm   = ChatOllama(model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT)
        chain = ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)
        return chain, ui_messages

    except Exception as e:
        st.sidebar.error(f"⚠️ Could not connect to Ollama: {e}")
        return None, ui_messages


# ─────────────────────────────────────────────────────────────
# SESSION SWITCH HELPERS
# ─────────────────────────────────────────────────────────────

def switch_session(session_id: int) -> None:
    """
    Load a session into the active UI state.

    Rebuilds the LangChain chain and replaces st.session_state.messages
    with the selected session's history from the database.

    Args:
        session_id: The session to switch to.
    """
    chain, history = load_chain(session_id)
    st.session_state.current_session_id = session_id
    st.session_state.conversation       = chain
    st.session_state.messages           = history


def new_session(username: str) -> None:
    """
    Create a brand-new empty session and switch to it immediately.
    Refreshes the sidebar sessions list in session state.
    """
    session_id = create_session(username)
    switch_session(session_id)
    st.session_state.sessions = get_user_sessions(username)


# ─────────────────────────────────────────────────────────────
# UI LAYER
# ─────────────────────────────────────────────────────────────

def main() -> None:
    """
    Application entry point.

    Initialises the database, sets session-state defaults, and routes
    to the auth screen or the chat screen.
    """
    st.set_page_config(page_title="Aria — AI Chat", layout="centered")
    init_db()

    st.session_state.setdefault("logged_in", False)

    if not st.session_state.logged_in:
        show_auth_ui()
    else:
        show_chat_ui()


def show_auth_ui() -> None:
    """
    Render the login / registration form.

    Validates minimum length before touching the database.
    On successful login, sets session state and re-runs into the chat UI.
    """
    st.title("✨ Aria — AI Chat")
    mode = st.radio("Mode", ["Login", "Sign Up"], horizontal=True)
    user = st.text_input("Username")
    pw   = st.text_input("Password", type="password")

    if mode == "Sign Up":
        if st.button("Register", use_container_width=True):
            if len(user.strip()) < MIN_USERNAME:
                st.error(f"Username must be at least {MIN_USERNAME} characters.")
            elif len(pw) < MIN_PASSWORD:
                st.error(f"Password must be at least {MIN_PASSWORD} characters.")
            elif add_user(user.strip(), pw):
                st.success("✅ Account created! Switch to Login.")
            else:
                st.error("Username already taken — choose another.")
    else:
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

    First-load behaviour:
      - Loads the user's session list from the database.
      - Auto-opens the most recent session, or creates one if none exist.

    Session naming:
      - A new session is stamped with the creation time (e.g. "27 Apr, 14:32").
      - On the user's first message the name is updated to a 40-char preview
        of that message, giving the sidebar meaningful labels at a glance.
    """
    username = st.session_state.username

    # ── First-load initialisation ─────────────────────────────
    if "sessions" not in st.session_state:
        st.session_state.sessions = get_user_sessions(username)

    if "current_session_id" not in st.session_state:
        if st.session_state.sessions:
            switch_session(st.session_state.sessions[0]["id"])
        else:
            new_session(username)

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"**{username}**")
        st.divider()

        if st.button("➕ New Chat", use_container_width=True):
            new_session(username)
            st.rerun()

        st.markdown("#### Sessions")

        active_id = st.session_state.current_session_id

        for sesh in st.session_state.sessions:
            sid       = sesh["id"]
            label     = sesh["name"]
            is_active = sid == active_id

            col_name, col_del = st.columns([5, 1])

            with col_name:
                # A bullet prefix visually marks the currently open session
                display = f"● {label}" if is_active else label
                if st.button(display, key=f"load_{sid}", use_container_width=True):
                    switch_session(sid)
                    st.rerun()

            with col_del:
                if st.button("🗑", key=f"del_{sid}", help="Delete this session"):
                    delete_session(sid)
                    st.session_state.sessions = get_user_sessions(username)

                    # If the deleted session was the active one, open the next
                    if sid == active_id:
                        if st.session_state.sessions:
                            switch_session(st.session_state.sessions[0]["id"])
                        else:
                            # All sessions deleted — create a fresh one
                            new_session(username)

                    st.rerun()

        st.divider()

        if st.button("🚪 Logout", use_container_width=True):
            for key in ["logged_in", "username", "conversation", "messages",
                        "current_session_id", "sessions"]:
                st.session_state.pop(key, None)
            st.rerun()

    # ── Chat header ───────────────────────────────────────────
    active_name = next(
        (s["name"] for s in st.session_state.sessions
         if s["id"] == st.session_state.current_session_id),
        "Chat"
    )
    st.title(f"💬 {active_name}")

    # ── Render stored messages ────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # ── Chat input ────────────────────────────────────────────
    if prompt := st.chat_input("Message Aria…"):
        if not st.session_state.conversation:
            st.error(
                f"⚠️ AI unavailable. Make sure Ollama is running and "
                f"`{OLLAMA_MODEL}` is pulled (`ollama pull {OLLAMA_MODEL}`)."
            )
            st.stop()

        session_id = st.session_state.current_session_id

        # On first message: rename the session to a preview of the prompt
        if not st.session_state.messages:
            preview = prompt[:40].strip()
            rename_session(session_id, preview)
            st.session_state.sessions = get_user_sessions(username)

        # Display and persist the user turn
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        save_message(session_id, username, "user", prompt)

        # Generate and display the assistant turn
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = st.session_state.conversation.invoke(prompt)
                answer = clean_response(result.get("response", ""))

        if answer:
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            save_message(session_id, username, "assistant", answer)
        else:
            st.warning("The model returned an empty response — please try again.")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()