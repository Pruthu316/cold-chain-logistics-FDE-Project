import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. SETUP & PATH RESOLUTION
# ==========================================
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parents[0]

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# load_dotenv runs BEFORE importing the tools so their env reads see your .env values
load_dotenv(project_root / ".env")

from src.agent_tools import query_telemetry_db, fetch_corridor_conditions, search_compliance_sop


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _env(name: str, default: str = "") -> str:
    """Read an env var and strip any trailing '# comment' left in the value."""
    return os.getenv(name, default).split("#")[0].strip()


# ==========================================
# 2. FACTORY INITIALIZATION: AGENT REASONER LLM
# ==========================================
AGENT_LLM_SETTING = _env("Agent_llm", "GEMINI").upper()

if AGENT_LLM_SETTING == "GEMINI":
    # Model names change often. Set GEMINI_MODEL in .env (e.g. GEMINI_MODEL=gemini-3.5-flash-lite)
    # so a deprecated name only needs a one-line edit there.
    gemini_model = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("CRITICAL: GEMINI_API_KEY is missing from your .env file.")

    print(f"✨ Brain Mode: Utilizing Google Gemini Reasoner ({gemini_model})...")
    from langchain_google_genai import ChatGoogleGenerativeAI

    # No temperature here: newer Gemini models use fixed sampling defaults and ignore it.
    llm = ChatGoogleGenerativeAI(
        model=gemini_model,
        google_api_key=gemini_key,   # explicit: the library defaults to GOOGLE_API_KEY
        max_output_tokens=2048,
    )

elif AGENT_LLM_SETTING == "OPENAI":
    print("🤖 Brain Mode: Utilizing Cloud OpenAI Reasoner (gpt-4o)...")
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

elif AGENT_LLM_SETTING == "DEEPSEEK":
    print("🐳 Brain Mode: Utilizing DeepSeek Cloud Reasoner (deepseek-v4-flash)...")
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="deepseek-v4-flash",               # deepseek-v4-flash, deepseek-v4-pro
        temperature=0,
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        max_tokens=2048,
    )

else:  # FALLBACK / DEFAULT RUNNER MODE
    print("🤗 Brain Mode: Local Fallback Activated. Binding Local Ollama (qwen2.5:7b)...")
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        from langchain_community.chat_models import ChatOllama
    llm = ChatOllama(model="qwen2.5:7b", temperature=0, num_predict=1024)

fde_tools = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]
llm_with_tools = llm.bind_tools(fde_tools)

# ==========================================
# 3. SYSTEM PROMPT (loaded once, injected on every LLM call)
# ==========================================
prompt_path = project_root / "src" / "prompts" / "system_prompt.txt"
try:
    system_instructions = prompt_path.read_text(encoding="utf-8")
except FileNotFoundError:
    print(f"Error: Could not find {prompt_path}")
    system_instructions = "You are a helpful AI assistant."  # Basic fallback

system_prompt = SystemMessage(content=system_instructions)


def message_text(content) -> str:
    """Gemini can return content as a list of blocks; flatten it to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


# ==========================================
# 4. GRAPH ARCHITECTURE ASSEMBLY
# ==========================================
def reasoning_node(state: AgentState):
    # The system prompt is prepended here instead of being stored in state. Gemini rejects a
    # conversation that contains only a system message, and this also saves a wasted LLM call.
    response = llm_with_tools.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}


print("⚙️ Compiling LangGraph FDE Orchestrator...")
graph_builder = StateGraph(AgentState)
graph_builder.add_node("reasoner", reasoning_node)
graph_builder.add_node("tools", ToolNode(fde_tools))

graph_builder.add_edge(START, "reasoner")
graph_builder.add_conditional_edges("reasoner", tools_condition)
graph_builder.add_edge("tools", "reasoner")

fde_agent = graph_builder.compile(checkpointer=MemorySaver())

# ==========================================
# 5. CHAT LOOP TESTING PANEL
# ==========================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("🚀 FDE Supply Chain Orchestrator State Machine Online")
    print(f"   Configured Execution: [LLM: {AGENT_LLM_SETTING}] -> [Embeddings: {_env('Embedding_model', 'LOCAL')}]")
    print("=" * 55 + "\n")

    thread_config = {"configurable": {"thread_id": "production_test_1"}}

    while True:
        user_input = input("\nDispatcher > ")
        if user_input.strip().lower() in ["exit", "quit"]:
            break
        if not user_input.strip():
            continue

        try:
            events = fde_agent.stream(
                {"messages": [("user", user_input)]},
                config=thread_config,
                stream_mode="updates",
            )
            for event in events:
                for node_name, node_state in event.items():
                    if node_name == "tools":
                        print("   [System] 🔄 Retrieving external data elements via ToolNode...")
                    elif node_name == "reasoner":
                        latest_msg = node_state["messages"][-1]
                        text = message_text(latest_msg.content).strip()
                        if text:
                            print(f"\n🤖 FDE Agent:\n{text}")
        except Exception as e:
            # Keeps the chat loop alive if the model call fails (bad model name, quota, network)
            print(f"\n⚠️ Agent error: {e}")
