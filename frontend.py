import os
import uuid
from html import escape

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk
from chatbot import (
    chatbot,
    retrieve_all_threads,
    retrieve_user_memories,
    mcp_tools,
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Nexus AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. THEME / CSS
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --bg: #0b1020;
        --panel: #121a2d;
        --panel-2: #172139;
        --line: #273552;
        --text: #eef2ff;
        --muted: #94a3bf;
        --accent: #9b8cff;
        --accent-2: #6e8cff;
        --green: #57d6a0;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: rgba(11, 16, 32, 0.88); }
    footer, #MainMenu { visibility: hidden; }

    .block-container {
        max-width: 1240px;
        padding-top: 1.5rem;
        padding-bottom: 7rem;
    }

    [data-testid="stSidebar"] {
        background: #10182a;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #f8faff;
        font-size: 25px;
        font-weight: 800;
        letter-spacing: -0.8px;
        margin-bottom: 3px;
    }

    .brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: linear-gradient(135deg, #8f7cff, #5d7cff);
        color: white;
        box-shadow: 0 7px 22px rgba(111, 104, 255, .25);
    }

    .brand-subtitle {
        color: var(--muted);
        font-size: 10px;
        letter-spacing: 1.7px;
        margin: 0 0 24px 48px;
    }

    .side-label {
        color: #8492b1;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.7px;
        text-transform: uppercase;
        margin: 22px 0 10px;
    }

    [data-testid="stSidebar"] .stButton button {
        border-radius: 10px;
        border: 1px solid #2b3856;
        background: #172139;
        color: #e8edff;
        min-height: 40px;
        text-align: left;
    }

    [data-testid="stSidebar"] .stButton button:hover {
        border-color: #8276ff;
        background: #202b48;
        color: white;
    }

    [data-testid="stSidebar"] .stButton button[kind="primary"] {
        background: linear-gradient(100deg, #7668e9, #627ef0);
        border: none;
        color: white;
    }

    .page-title {
        color: #f7f8ff;
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.2;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 13px;
        margin-top: 6px;
    }

    .online-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        border: 1px solid rgba(87, 214, 160, .25);
        background: rgba(87, 214, 160, .08);
        color: #7de4b7;
        border-radius: 30px;
        padding: 7px 11px;
        font-size: 11px;
        font-weight: 700;
        white-space: nowrap;
    }

    .online-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #57d6a0;
        box-shadow: 0 0 10px rgba(87, 214, 160, .7);
    }

    .welcome-wrap { padding: 46px 20px 22px; text-align: center; }

    .welcome-orb {
        width: 68px;
        height: 68px;
        margin: 0 auto 18px;
        display: flex;
        justify-content: center;
        align-items: center;
        border-radius: 22px;
        background: linear-gradient(135deg, #8c7bff, #557dff);
        color: white;
        font-size: 32px;
        box-shadow: 0 12px 38px rgba(111, 104, 255, .24);
    }

    .welcome-heading {
        color: #f5f6ff;
        font-size: clamp(27px, 4vw, 37px);
        font-weight: 800;
        letter-spacing: -1.1px;
        margin-bottom: 9px;
    }

    .welcome-copy {
        color: #9aa8c4;
        font-size: 14px;
        max-width: 570px;
        margin: 0 auto;
        line-height: 1.65;
    }

    .feature-card {
        min-height: 128px;
        padding: 18px;
        border: 1px solid #2a3856;
        border-radius: 15px;
        background: linear-gradient(145deg, #17223a, #121b2f);
        margin-bottom: 10px;
    }

    .feature-icon { font-size: 20px; margin-bottom: 9px; }
    .feature-title { color: #edf0ff; font-size: 13px; font-weight: 750; margin-bottom: 5px; }
    .feature-copy { color: #93a1bd; font-size: 11px; line-height: 1.5; }

    [data-testid="stChatMessage"] {
        background: #141e33;
        border: 1px solid #293854;
        border-radius: 16px;
        padding: 14px 17px;
        margin: 12px 0;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #18233b;
    }

    [data-testid="stChatInput"] {
        border: 1px solid #45547a;
        border-radius: 17px;
        background: #151f35;
        box-shadow: 0 8px 28px rgba(0, 0, 0, .18);
    }

    [data-testid="stChatInput"] textarea { color: #f4f6ff; }
    [data-testid="stChatInput"] textarea::placeholder { color: #8997b4; }

    .gallery-heading {
        color: #f2f4ff;
        font-size: 19px;
        font-weight: 800;
        letter-spacing: -.3px;
        margin: 28px 0 5px;
    }

    .gallery-subtitle { color: #92a0bc; font-size: 12px; margin-bottom: 14px; }

    .image-card {
        background: #141e33;
        border: 1px solid #2b3a59;
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 16px;
    }

    .image-caption { color: #aeb9d0; font-size: 11px; padding: 9px 3px 2px; }
    .footer { color: #73819e; text-align: center; font-size: 10px; padding: 28px 0 8px; letter-spacing: .4px; }

    div[data-testid="stStatusWidget"] {
        background: #141e33;
        border: 1px solid #2a3855;
        border-radius: 12px;
    }

    @media (max-width: 700px) {
        .block-container { padding-top: 1rem; padding-left: 1rem; padding-right: 1rem; }
        .page-title { font-size: 23px; }
        .welcome-wrap { padding: 28px 5px 15px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. USER ID + THREAD / STATE HELPERS
# ============================================================

if "user_id" not in st.session_state:
    st.session_state["user_id"] = os.getenv("NEXUS_USER_ID", "default_user")


def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    thread_id = str(thread_id)
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].insert(0, thread_id)


def reset_chat():
    new_id = generate_thread_id()
    st.session_state["thread_id"] = new_id
    st.session_state["message_history"] = []
    add_thread(new_id)


def get_graph_state(thread_id):
    config = {
        "configurable": {
            "thread_id": str(thread_id),
            "user_id": st.session_state["user_id"],
        }
    }
    try:
        return chatbot.get_state(config)
    except Exception:
        return None


def get_thread_messages(thread_id):
    state = get_graph_state(thread_id)
    if not state or not state.values:
        return []
    return state.values.get("messages", [])


def get_thread_images(thread_id):
    state = get_graph_state(thread_id)
    if not state or not state.values:
        return []
    return state.values.get("generated_images", [])


def format_conversation(messages):
    formatted = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            if getattr(msg, "tool_calls", None):
                continue
            role = "assistant"
        else:
            continue

        content = msg.content

        if isinstance(content, str):
            display_content = content
        elif isinstance(content, list):
            display_content = "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            display_content = str(content)

        if display_content.strip():
            formatted.append({"role": role, "content": display_content})

    return formatted


def load_conversation(thread_id):
    return format_conversation(get_thread_messages(thread_id))


def get_thread_title(thread_id):
    try:
        messages = get_thread_messages(thread_id)
        user_messages = [
            msg.content.strip().replace("\n", " ")
            for msg in messages
            if isinstance(msg, HumanMessage)
            and isinstance(msg.content, str)
            and msg.content.strip()
        ]

        if not user_messages:
            return "New conversation"

        first = user_messages[0]
        return first[:32] + ("…" if len(first) > 32 else "")
    except Exception:
        return "New conversation"


# ============================================================
# 4. SESSION STATE
# ============================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = [
        str(thread_id) for thread_id in retrieve_all_threads()
    ]

if "history_search" not in st.session_state:
    st.session_state["history_search"] = ""

if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None

add_thread(st.session_state["thread_id"])

# Load selected thread's messages when needed.
if not st.session_state["message_history"]:
    st.session_state["message_history"] = load_conversation(
        st.session_state["thread_id"]
    )

# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-mark">✦</span>
            <span>NEXUS <span style="color:#a99cff;">AI</span></span>
        </div>
        <div class="brand-subtitle">YOUR INTELLIGENT AI WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New conversation", type="primary", use_container_width=True):
        reset_chat()
        st.rerun()

    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    st.caption("SQLite: conversation history · PostgreSQL: long-term user memory.")

    st.markdown('<div class="side-label">Conversation history</div>', unsafe_allow_html=True)

    search_query = st.text_input(
        "Search conversations",
        placeholder="Find a conversation...",
        label_visibility="collapsed",
        key="history_search",
    )

    thread_ids = st.session_state["chat_threads"]

    if not thread_ids:
        st.caption("No conversations yet.")
    else:
        for thread_id in thread_ids:
            title = get_thread_title(thread_id)

            if search_query and search_query.lower() not in title.lower():
                continue

            is_active = thread_id == st.session_state["thread_id"]
            label = ("● " if is_active else "○ ") + title

            if st.button(
                label,
                key=f"thread_{thread_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["thread_id"] = thread_id
                st.session_state["message_history"] = load_conversation(thread_id)
                st.rerun()

    st.divider()

    with st.expander("Long-term memory", expanded=False):
        try:
            saved_memories = retrieve_user_memories(st.session_state["user_id"])
            if saved_memories:
                for memory in saved_memories:
                    st.markdown(f"- {escape(str(memory))}")
            else:
                st.caption("No memories saved for this user yet.")
        except Exception as memory_error:
            st.caption(f"Memory store unavailable: {escape(str(memory_error))}")

    st.markdown('<div class="side-label">Connected services</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="color:#aab6cf;font-size:12px;line-height:2.1;">
            <div>✦ Groq — Chat intelligence</div>
            <div>⌘ LangGraph — Workflow</div>
            <div>◈ Cloudflare — Image generation</div>
            <div>▤ SQLite — Conversation history</div>
            <div>◉ PostgreSQL — Long-term memory</div>
            <div>⌕ Tavily — Web search</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">MCP Integration</div>', unsafe_allow_html=True)

    if mcp_tools:
        st.success("MCP tools loaded")
        st.caption(f"{len(mcp_tools)} MCP tool(s) discovered")

        with st.expander("View discovered MCP tools", expanded=False):
            for mcp_tool in mcp_tools:
                st.markdown(f"**⚡ {escape(mcp_tool.name)}**")
                if getattr(mcp_tool, "description", None):
                    st.caption(escape(mcp_tool.description))
    else:
        st.warning("No MCP tools loaded")
        st.caption("Check MCP_SERVER_URL, transport, authentication and backend logs.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Nexus AI · Personal AI assistant")

# ============================================================
# 6. MAIN HEADER
# ============================================================

header_left, header_right = st.columns([5, 1])

with header_left:
    st.markdown(
        """
        <div class="page-title">Nexus AI Assistant</div>
        <div class="page-subtitle">
            Think, create, search and build — all in one workspace.
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown(
        """
        <div style="text-align:right;padding-top:7px;">
            <span class="online-pill">
                <span class="online-dot"></span> SYSTEM READY
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ============================================================
# 7. WELCOME SCREEN / QUICK PROMPTS
# ============================================================

if not st.session_state["message_history"]:
    st.markdown(
        """
        <div class="welcome-wrap">
            <div class="welcome-orb">✦</div>
            <div class="welcome-heading">What can we create today?</div>
            <div class="welcome-copy">
                Ask a question, explore an idea, search the web,
                solve a calculation or use an MCP-connected tool.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    quick_prompts = [
        ("✧  Learn something", "Explain LangGraph in simple terms with an example."),
        ("⌘  Build with code", "Help me debug a Python error."),
        ("⚡  Use MCP tools", "What tools are available through your MCP server?"),
    ]

    for col, (title, prompt) in zip([c1, c2, c3], quick_prompts):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{escape(title.split()[0])}</div>
                    <div class="feature-title">{escape(title.split('  ', 1)[-1])}</div>
                    <div class="feature-copy">{escape(prompt)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Try this prompt",
                key=f"quick_{title}",
                use_container_width=True,
            ):
                st.session_state["pending_prompt"] = prompt
                st.rerun()

# ============================================================
# 8. DISPLAY CONVERSATION
# ============================================================

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ============================================================
# 9. GENERATED IMAGE GALLERY
# ============================================================

saved_images = get_thread_images(st.session_state["thread_id"])
valid_images = [
    image_path
    for image_path in saved_images
    if isinstance(image_path, str) and os.path.isfile(image_path)
]

if valid_images:
    st.markdown(
        """
        <div class="gallery-heading">▧ Generated images</div>
        <div class="gallery-subtitle">
            Images created in this conversation · Stored locally
        </div>
        """,
        unsafe_allow_html=True,
    )

    gallery_columns = st.columns(2)

    for index, image_path in enumerate(valid_images):
        with gallery_columns[index % 2]:
            st.markdown('<div class="image-card">', unsafe_allow_html=True)
            st.image(image_path, use_container_width=True, output_format="auto")

            image_name = os.path.basename(image_path)
            st.markdown(
                f'<div class="image-caption">✦ {escape(image_name)}</div>',
                unsafe_allow_html=True,
            )

            try:
                with open(image_path, "rb") as image_file:
                    image_bytes = image_file.read()

                st.download_button(
                    "↓  Download image",
                    data=image_bytes,
                    file_name=image_name,
                    mime="image/jpeg",
                    key=f"download_{st.session_state['thread_id']}_{index}",
                    use_container_width=True,
                )
            except OSError:
                st.caption("Unable to read this image file.")

            st.markdown("</div>", unsafe_allow_html=True)

if saved_images and len(valid_images) < len(saved_images):
    st.caption(
        f"{len(saved_images) - len(valid_images)} previously generated "
        "image file(s) could not be found on this device."
    )

# ============================================================
# 10. STREAMING TOOL HELPERS
# ============================================================

def get_tool_names(message_chunk):
    """Extract tool names from a streamed LangChain AI message chunk."""
    names = []

    tool_call_chunks = getattr(message_chunk, "tool_call_chunks", None) or []
    for chunk in tool_call_chunks:
        if isinstance(chunk, dict) and chunk.get("name"):
            names.append(chunk["name"])

    tool_calls = getattr(message_chunk, "tool_calls", None) or []
    for call in tool_calls:
        if isinstance(call, dict) and call.get("name"):
            names.append(call["name"])

    # Preserve order and remove duplicates.
    return list(dict.fromkeys(names))


def display_tool_name(tool_name):
    if tool_name.startswith("mcp_"):
        return f"MCP: {tool_name[len('mcp_'):]}"
    return tool_name

# ============================================================
# 11. CHAT INPUT + GRAPH EXECUTION
# ============================================================

typed_input = st.chat_input(
    "Message Nexus AI… Ask anything or describe an image to create.",
    key="nexus_chat_input",
)

user_input = st.session_state["pending_prompt"] or typed_input

if user_input and user_input.strip():
    user_input = user_input.strip()
    st.session_state["pending_prompt"] = None

    thread_id = st.session_state["thread_id"]

    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": st.session_state["user_id"],
        },
        "metadata": {"thread_id": thread_id},
        "run_name": "nexus_chat",
    }

    st.session_state["message_history"].append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        with st.chat_message("assistant"):
            active_tools = []
            assistant_text = ""

            with st.status("Nexus AI is thinking…", expanded=True) as status:

                def response_stream():
                    nonlocal_dummy = None  # Keeps this generator self-contained.

                    for part in chatbot.stream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=config,
                        stream_mode=["messages", "tasks"],
                        version="v2",
                    ):
                        event_type = part.get("type")

                        # LangGraph task events show when nodes start/finish.
                        if event_type == "tasks":
                            task_data = part.get("data", {})
                            task_name = task_data.get("name")

                            if task_name == "tools" and "input" in task_data:
                                names = ", ".join(
                                    display_tool_name(name)
                                    for name in active_tools
                                ) or "tool"
                                status.update(
                                    label=f"Executing {names}…",
                                    state="running",
                                    expanded=True,
                                )

                            elif task_name == "tools" and "result" in task_data:
                                active_tools.clear()
                                status.update(
                                    label="Tools finished. Preparing answer…",
                                    state="running",
                                    expanded=False,
                                )

                            elif (
                                task_name == "image_generation_node"
                                and "input" in task_data
                            ):
                                status.update(
                                    label="Creating your image with Cloudflare FLUX…",
                                    state="running",
                                    expanded=True,
                                )

                            elif (
                                task_name == "image_generation_node"
                                and "result" in task_data
                            ):
                                status.update(
                                    label="Image created. Preparing response…",
                                    state="running",
                                    expanded=False,
                                )

                            continue

                        if event_type != "messages":
                            continue

                        message_chunk, metadata = part.get("data", (None, {}))

                        if metadata.get("langgraph_node") != "chat_node":
                            continue

                        if not isinstance(message_chunk, AIMessageChunk):
                            continue

                        tool_names = get_tool_names(message_chunk)

                        if tool_names:
                            for tool_name in tool_names:
                                if tool_name not in active_tools:
                                    active_tools.append(tool_name)

                                if tool_name == "generate_image":
                                    status.update(
                                        label="Preparing your image…",
                                        state="running",
                                        expanded=True,
                                    )
                                elif tool_name.startswith("mcp_"):
                                    status.update(
                                        label=(
                                            "⚡ Executing MCP tool: "
                                            f"{tool_name[len('mcp_'):] }…"
                                        ),
                                        state="running",
                                        expanded=True,
                                    )
                                else:
                                    status.update(
                                        label=f"Preparing {tool_name}…",
                                        state="running",
                                        expanded=True,
                                    )
                            continue

                        # Do not display tool-call argument fragments as chat text.
                        if (
                            getattr(message_chunk, "tool_call_chunks", None)
                            or getattr(message_chunk, "tool_calls", None)
                        ):
                            continue

                        content = message_chunk.content

                        if isinstance(content, str) and content:
                            status.update(
                                label="Writing response…",
                                state="running",
                                expanded=False,
                            )
                            yield content

                        elif isinstance(content, list):
                            for block in content:
                                if (
                                    isinstance(block, dict)
                                    and block.get("type") == "text"
                                    and block.get("text")
                                ):
                                    yield block["text"]

                assistant_text = st.write_stream(response_stream())

                status.update(
                    label="Ready",
                    state="complete",
                    expanded=False,
                )

        if isinstance(assistant_text, str) and assistant_text.strip():
            st.session_state["message_history"].append(
                {"role": "assistant", "content": assistant_text}
            )

        # Reload persisted graph state and image gallery after completion.
        st.rerun()

    except Exception as error:
        st.error(f"Unable to complete this request: {error}")

# ============================================================
# 12. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        NEXUS AI &nbsp;·&nbsp; GROQ &nbsp;·&nbsp; LANGGRAPH
        &nbsp;·&nbsp; MCP SERVER &nbsp;·&nbsp; CLOUDFLARE WORKERS AI
    </div>
    """,
    unsafe_allow_html=True,
)
