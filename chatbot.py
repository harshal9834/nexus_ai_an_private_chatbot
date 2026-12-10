
import sqlite3
import os
import requests
import base64
import operator
import uuid
import asyncio
import traceback
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path
from typing import TypedDict, Annotated, List

from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig

from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)

from langchain_core.tools import tool, StructuredTool
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.postgres import PostgresStore
from langgraph.store.base import BaseStore
from langgraph.prebuilt import ToolNode

from langchain_tavily import TavilySearch
from langchain_mcp_adapters.client import MultiServerMCPClient


# ==========================================
# 1. Load Environment Variables
# ==========================================

load_dotenv()

CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")

# Remote MCP server configuration (.env)
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "https://harshalmahajan.fastmcp.app/mcp").strip()
MCP_TRANSPORT = os.getenv("MCP_TRANSPORT", "streamable_http").strip().lower()
MCP_AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN", "").strip()

# PostgreSQL is used for long-term user memories.
# Example: postgresql://postgres:password@localhost:5432/postgres?sslmode=disable
POSTGRES_URI = os.getenv("POSTGRES_URI")
if not POSTGRES_URI:
    raise ValueError("POSTGRES_URI is missing. Add it to your .env file.")


# ==========================================
# 2. Database Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

database = str(BASE_DIR / "chatbot.db")

# Folder to save generated images
IMAGE_DIR = BASE_DIR / "generated_images"
IMAGE_DIR.mkdir(exist_ok=True)


# ==========================================
# 3. Initialize Groq LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
    streaming=True
)



# ==========================================
# 3A. Long-Term Memory Extraction
# ==========================================

class MemoryItem(BaseModel):
    text: str = Field(description="One short, factual user memory")
    is_new: bool = Field(description="True only if this memory is not already stored")


class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)


MEMORY_PROMPT = """
You maintain long-term memory for this chatbot.

Existing user memories:
{existing_memories}

Read the latest user message and extract only useful, stable user-specific facts,
such as their name, role, interests, preferences, ongoing projects, or goals.

Rules:
- Do not store ordinary questions or temporary one-time requests.
- Do not guess or infer facts.
- Keep each memory short and atomic.
- Mark is_new=true only when the information is not already represented above.
- If there is nothing worth remembering, return should_write=false and no memories.
"""

# Uses the configured Groq model for structured memory extraction.
memory_extractor = llm.with_structured_output(MemoryDecision)


# ==========================================
# 4. Initialize Search Tool
# ==========================================

tavily_search = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="basic",
    include_answer=True,
    include_raw_content=False
)


# ==========================================
# 5. Calculator Tool
# ==========================================

@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str
) -> dict:
    """
    Perform basic arithmetic operations.
    Supported operations: add, sub, mul, div.
    """

    try:

        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":

            if second_num == 0:
                return {
                    "error": "Division by zero is not allowed"
                }

            result = first_num / second_num

        else:
            return {
                "error": f"Unsupported operation: {operation}"
            }

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ==========================================
# 6. Stock Price Tool
# ==========================================

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price using Alpha Vantage.
    Example symbols: IBM, AAPL, TSLA.
    """

    if not ALPHA_VANTAGE_API_KEY:
        return {
            "error": "Alpha Vantage API key not found"
        }

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": ALPHA_VANTAGE_API_KEY
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        return {
            "error": str(e)
        }


# ==========================================
# 7. Image Generation Routing Tool
# ==========================================

@tool
def generate_image(prompt: str) -> str:
    """
    Use this tool whenever the user asks to generate, create,
    draw, or make an image.

    Provide a detailed prompt describing the image.

    The actual image will be generated by the
    image_generation_node.
    """

    return "Image generation request received."


# ==========================================
# 8. Connect MCP Server and Load MCP Tools
# ==========================================

def _run_async_safely(coro):
    """
    Run an async MCP operation from this synchronous LangGraph backend.
    If an event loop is already running (for example, in some UI runtimes),
    execute the coroutine in a separate thread with its own event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def load_mcp_tools():
    """
    Connect to the configured remote MCP server and discover its tools.
    Supported transports depend on the MCP server, commonly:
      - streamable_http
      - sse
    """
    if not MCP_SERVER_URL:
        print("MCP_SERVER_URL is not configured. Skipping MCP connection.")
        return []

    if MCP_TRANSPORT not in {"streamable_http", "sse"}:
        raise ValueError(
            "Unsupported MCP_TRANSPORT. Use 'streamable_http' or 'sse'."
        )

    server_config = {
        "transport": MCP_TRANSPORT,
        "url": MCP_SERVER_URL,
    }

    if MCP_AUTH_TOKEN:
        server_config["headers"] = {
            "Authorization": f"Bearer {MCP_AUTH_TOKEN}"
        }

    try:
        client = MultiServerMCPClient({"remote_mcp": server_config})
        discovered_tools = _run_async_safely(client.get_tools())

        sync_mcp_tools = []

        for mcp_tool in discovered_tools:
            # Prefix MCP tools to avoid naming collisions with local tools.
            exposed_name = f"mcp_{mcp_tool.name}"

            def make_sync_function(async_tool):
                def call_mcp_tool(**tool_args):
                    return _run_async_safely(async_tool.ainvoke(tool_args))
                return call_mcp_tool

            tool_kwargs = {
                "func": make_sync_function(mcp_tool),
                "name": exposed_name,
                "description": (
                    f"MCP server tool: {mcp_tool.description or mcp_tool.name}"
                ),
            }

            if getattr(mcp_tool, "args_schema", None) is not None:
                tool_kwargs["args_schema"] = mcp_tool.args_schema

            sync_mcp_tools.append(StructuredTool.from_function(**tool_kwargs))

        print(
            f"Connected to MCP server. Discovered "
            f"{len(sync_mcp_tools)} tool(s): "
            f"{[item.name for item in sync_mcp_tools]}"
        )
        return sync_mcp_tools

    except Exception as exc:
        # Keep the chatbot available, but print the complete nested error.
        # ExceptionGroup.__str__ only shows a generic TaskGroup message;
        # the traceback reveals the actual HTTP / transport / auth failure.
        print("\n========== MCP CONNECTION ERROR ==========", flush=True)
        print(f"Endpoint: {MCP_SERVER_URL}", flush=True)
        print(f"Transport: {MCP_TRANSPORT}", flush=True)
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        if isinstance(exc, BaseExceptionGroup):
            print("\nNested MCP exceptions:", flush=True)
            pending = list(exc.exceptions)
            while pending:
                nested = pending.pop(0)
                print(f"- {type(nested).__name__}: {nested}", flush=True)
                if isinstance(nested, BaseExceptionGroup):
                    pending.extend(nested.exceptions)

        print("========== END MCP ERROR ==========\n", flush=True)
        return []


mcp_tools = load_mcp_tools()


# ==========================================
# 9. Bind Tools with LLM
# ==========================================

# Existing local tools + dynamically discovered MCP tools.
tools = [
    tavily_search,
    get_stock_price,
    calculator,
] + mcp_tools

# Image generation is routed through its dedicated LangGraph node.
llm_tools = tools + [generate_image]

llm_with_tools = llm.bind_tools(llm_tools)


# ==========================================
# 10. Define Chatbot State
# ==========================================

class ChatState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]

    generated_images: Annotated[
        list[str],
        operator.add
    ]


# ==========================================
# 11. Define Chat Node
# ==========================================

def remember_node(
    state: ChatState,
    config: RunnableConfig,
    *,
    store: BaseStore
):
    """
    Extract stable facts from the latest human message and save them
    in PostgreSQL under this user's namespace.
    """
    # Tool/AI messages can revisit the graph; only extract from HumanMessage.
    last_message = state["messages"][-1]
    if not isinstance(last_message, HumanMessage):
        return {}

    user_id = config["configurable"].get("user_id")
    if not user_id:
        raise ValueError(
            "user_id is missing. Pass configurable.user_id when invoking the graph."
        )

    namespace = ("users", str(user_id), "memories")

    # Retrieve memories already saved for this user.
    existing_items = store.search(namespace, limit=100)
    existing_memories = "\\n".join(
        item.value.get("data", "")
        for item in existing_items
        if item.value.get("data")
    ) or "(no memories saved yet)"

    latest_user_text = str(last_message.content)

    decision = memory_extractor.invoke(
        [
            SystemMessage(
                content=MEMORY_PROMPT.format(
                    existing_memories=existing_memories
                )
            ),
            HumanMessage(content=latest_user_text),
        ]
    )

    if decision.should_write:
        for memory in decision.memories:
            memory_text = memory.text.strip()

            if memory.is_new and memory_text:
                store.put(
                    namespace,
                    str(uuid.uuid4()),
                    {"data": memory_text}
                )

    return {}


def chat_node(
    state: ChatState,
    config: RunnableConfig,
    *,
    store: BaseStore
):
    messages = state["messages"]

    user_id = config["configurable"].get("user_id")
    if not user_id:
        raise ValueError(
            "user_id is missing. Pass configurable.user_id when invoking the graph."
        )

    namespace = ("users", str(user_id), "memories")

    # Load this user's long-term memories from PostgreSQL.
    memory_items = store.search(namespace, limit=100)
    user_memories = "\\n".join(
        item.value.get("data", "")
        for item in memory_items
        if item.value.get("data")
    ) or "(no saved memories)"

    system_message = SystemMessage(
        content=f"""
        You are Nexus AI, an intelligent AI assistant.

        LONG-TERM USER MEMORY:
        {user_memories}

        Use these memories only when relevant. Do not invent personal details.
        Do not reveal the memory database or its internal implementation.

        You can answer normal questions and use tools.

        IMPORTANT:
        1. If the user asks to generate, create, draw,
           or make an image, call the generate_image tool.
        2. Provide a detailed image prompt to that tool.
        3. Do not claim that an image was generated yourself.
        4. Use calculator for mathematical calculations.
        5. Use get_stock_price for stock price requests.
        6. Use tavily_search for web searches.
        7. Call only one tool at a time.
        8. If image generation returns an error, explain the actual error;
           do not claim an image was created.
        """
    )

    response = llm_with_tools.invoke(
        [system_message] + messages
    )

    return {
        "messages": [response]
    }


# ==========================================
# 12. Image Generation Node
# ==========================================

def image_generation_node(state: ChatState):
    """
    Generate an image using Cloudflare Workers AI FLUX.1 Schnell.
    Save the returned Base64 JPEG image locally.
    """

    last_message = state["messages"][-1]

    image_call = next(
        (
            call for call in getattr(last_message, "tool_calls", [])
            if call["name"] == "generate_image"
        ),
        None
    )

    if image_call is None:
        return {
            "messages": [
                AIMessage(
                    content="No image-generation request was found."
                )
            ]
        }

    prompt = str(image_call["args"].get("prompt", "")).strip()

    if not prompt:
        return {
            "messages": [
                ToolMessage(
                    content="Image generation failed: the prompt is empty.",
                    tool_call_id=image_call["id"]
                )
            ]
        }

    if len(prompt) > 2048:
        prompt = prompt[:2048]

    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        missing = []

        if not CLOUDFLARE_ACCOUNT_ID:
            missing.append("CLOUDFLARE_ACCOUNT_ID")

        if not CLOUDFLARE_API_TOKEN:
            missing.append("CLOUDFLARE_API_TOKEN")

        return {
            "messages": [
                ToolMessage(
                    content=(
                        "Image generation is not configured. Missing .env "
                        "variable(s): " + ", ".join(missing)
                    ),
                    tool_call_id=image_call["id"]
                )
            ]
        }

    try:
        # Cloudflare Workers AI REST API endpoint.
        model_id = "@cf/black-forest-labs/flux-1-schnell"

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"
        )

        headers = {
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json"
        }

        payload = {
            "prompt": prompt,
            "steps": 4
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=180
        )

        # Preserve the API's useful error details.
        if not response.ok:
            try:
                error_body = response.json()
            except ValueError:
                error_body = response.text[:1000]

            raise RuntimeError(
                f"Cloudflare API returned HTTP {response.status_code}: "
                f"{error_body}"
            )

        result = response.json()

        if not result.get("success", False):
            raise RuntimeError(
                f"Cloudflare reported an unsuccessful request: "
                f"{result.get('errors', result)}"
            )

        image_base64 = result.get("result", {}).get("image")

        if not image_base64:
            raise RuntimeError(
                "Cloudflare response did not contain result.image."
            )

        image_bytes = base64.b64decode(image_base64, validate=True)

        image_name = f"image_{uuid.uuid4().hex}.jpg"
        image_path = IMAGE_DIR / image_name

        with open(image_path, "wb") as image_file:
            image_file.write(image_bytes)

        return {
            "messages": [
                ToolMessage(
                    content=(
                        "Image generated successfully and saved at: "
                        f"{image_path}"
                    ),
                    tool_call_id=image_call["id"]
                )
            ],
            "generated_images": [str(image_path)]
        }

    except Exception as e:
        error_text = str(e)
        print("CLOUDFLARE IMAGE GENERATION ERROR:", error_text)

        return {
            "messages": [
                ToolMessage(
                    content=f"Image generation failed: {error_text}",
                    tool_call_id=image_call["id"]
                )
            ]
        }


# ==========================================
# 13. Conditional Routing Function
# ==========================================

def route_after_chat(state: ChatState):

    last_message = state["messages"][-1]

    # If LLM does not call any tool
    if not isinstance(last_message, AIMessage):
        return END

    if not last_message.tool_calls:
        return END

    # Check whether the user requested image generation
    for tool_call in last_message.tool_calls:

        if tool_call["name"] == "generate_image":
            return "image_generation_node"

    # Otherwise execute normal tools
    return "tools"


# ==========================================
# 14. Create Tool Node
# ==========================================

tool_node = ToolNode(tools)


# ==========================================
# 15. SQLite Connection
# ==========================================

conn = sqlite3.connect(
    database,
    check_same_thread=False
)

checkpointer = SqliteSaver(conn)

checkpointer.setup()


# ==========================================
# 16. Build LangGraph Workflow
# ==========================================

graph = StateGraph(ChatState)

# Add Nodes
graph.add_node("remember_node", remember_node)
graph.add_node("chat_node", chat_node)

graph.add_node("tools", tool_node)

graph.add_node(
    "image_generation_node",
    image_generation_node
)


# Add Starting Edge
# Add Starting Edge
graph.add_edge(START, "remember_node")

# Connect Remember Node to Chat Node
graph.add_edge("remember_node", "chat_node")

# Add Conditional Routing
graph.add_conditional_edges(
    "chat_node",
    route_after_chat,
    {
        "image_generation_node": "image_generation_node",
        "tools": "tools",
        END: END
    }
)


# After normal tool execution
graph.add_edge("tools", "chat_node")


# After image generation
graph.add_edge(
    "image_generation_node",
    "chat_node"
)


# ==========================================
# 17. Compile Chatbot
# ==========================================

# Keep the PostgresStore connection open for the lifetime of this app.
# The SQLite checkpointer remains responsible for thread conversation history.
import atexit

postgres_store_context = PostgresStore.from_conn_string(POSTGRES_URI)
memory_store = postgres_store_context.__enter__()
memory_store.setup()

# Close the PostgreSQL store cleanly when the Python process exits.
atexit.register(
    postgres_store_context.__exit__,
    None,
    None,
    None
)

chatbot = graph.compile(
    checkpointer=checkpointer,
    store=memory_store
)


# ==========================================
# 18. Retrieve All Conversation Threads
# ==========================================

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        thread_id = (
            checkpoint.config["configurable"]["thread_id"]
        )

        all_threads.add(thread_id)

    return list(all_threads)


# ==========================================
# 19. Inspect Long-Term Memories
# ==========================================

def retrieve_user_memories(user_id: str):
    """Return all long-term memories saved for one user."""
    namespace = ("users", str(user_id), "memories")
    items = memory_store.search(namespace, limit=100)
    return [
        item.value.get("data", "")
        for item in items
        if item.value.get("data")
    ]


# ==========================================
# 20. Test Chatbot
# ==========================================

if __name__ == "__main__":

    config = {
        "configurable": {
            "thread_id": "1",
            "user_id": "default_user"
        }
    }

    response = chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Generate an image of a futuristic robot in a smart city."
                )
            ]
        },
        config=config
    )

    print("\nFinal Response:")

    print(response["messages"][-1].content)

    print("\nGenerated Images:")

    print(response.get("generated_images", []))


# ==========================================
# 21. Display All Threads
# ==========================================

print(
    "Available Threads:",
    retrieve_all_threads()
)
