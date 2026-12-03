import os
import re
import urllib.parse
import requests
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from langchain_core.tools import tool
from langchain_pinecone import PineconeVectorStore

# ==========================================
# 1. ENVIRONMENT & DYNAMIC INDEX ATTACHMENT
# ==========================================
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

load_dotenv(dotenv_path=project_root / ".env")

# --- Names below match your .env exactly (env var names are case-sensitive) ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDINGS_MODEL_SETTING = os.getenv("Embedding_model", "LOCAL").split("#")[0].strip().upper()
LOCAL_EMBEDDING_MODEL = os.getenv("Local_embedding_model", "BAAI/bge-m3").split("#")[0].strip()
AGENT_LLM = os.getenv("Agent_llm", "GEMINI").split("#")[0].strip().upper()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# Runtime DB access uses the limited agent login only (never sa).
db_host = os.getenv("SQL_SERVER_HOST", "localhost")
db_port = os.getenv("SQL_SERVER_PORT", "1433")
db_user = os.getenv("SQL_AGENT_USER", "USR_FDE_RO")
db_password = os.getenv("SQL_AGENT_PASSWORD")
# Add SQL_DATABASE=<your database name> to .env. Must be the DB that contains FDE_VIEWS.VW_ACTIVE_FLEET.
db_name = os.getenv("SQL_DATABASE", "master")

if not PINECONE_API_KEY:
    raise ValueError("CRITICAL: Ensure PINECONE_API_KEY is present in your active .env profile.")


def get_cached_huggingface_embeddings(model_name: str):
    """
    Loads and locks the HuggingFace model weights into the machine's global RAM.
    If called again during any subsequent script rerun, it returns instantly.
    """
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _load_model(name: str):
        print(f"🧠 MEMORY SEED: Permanently caching local model [{name}] in global RAM...")
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=name,
            model_kwargs={"device": "cpu"},
        )

    return _load_model(model_name)


if EMBEDDINGS_MODEL_SETTING == "OPENAI":
    from langchain_openai import OpenAIEmbeddings

    print("🤖 Mode: Connecting to Cloud OpenAI Index (1536 Dim Space)...")
    embeddings = OpenAIEmbeddings()
    INDEX_NAME = "fde-sop-index-openai"
else:
    print(f"🤗 Mode: Connecting to Local Fallback [{LOCAL_EMBEDDING_MODEL}] Index (1024 Dim Space)...")

    try:
        import streamlit as st

        if st.runtime.exists():
            embeddings = get_cached_huggingface_embeddings(LOCAL_EMBEDDING_MODEL)
        else:
            from langchain_huggingface import HuggingFaceEmbeddings
            embeddings = HuggingFaceEmbeddings(
                model_name=LOCAL_EMBEDDING_MODEL, model_kwargs={"device": "cpu"}
            )
    except ImportError:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL, model_kwargs={"device": "cpu"}
        )

    INDEX_NAME = "fde-sop-index-local"

vector_store = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# ==========================================
# 2. SQL ENGINE + QUERY SAFETY
# ==========================================
_engine = None


def get_engine():
    """Create the SQLAlchemy engine once and reuse it across tool calls."""
    global _engine
    if _engine is None:
        if not db_password:
            raise ValueError("SQL_AGENT_PASSWORD is missing from your .env file.")
        connection_string = (
            "DRIVER={ODBC Driver 18 for SQL Server};"
            f"SERVER={db_host},{db_port};"
            f"DATABASE={db_name};"
            f"UID={db_user};"
            f"PWD={db_password};"
            "Encrypt=no;"
            "TrustServerCertificate=yes;"
        )
        params = urllib.parse.quote_plus(connection_string)
        _engine = create_engine(
            f"mssql+pyodbc:///?odbc_connect={params}",
            pool_pre_ping=True,
        )
    return _engine


_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|EXEC|EXECUTE|MERGE|GRANT|REVOKE|INTO|OPENROWSET|OPENQUERY|BULK)\b"
    r"|\bxp_\w+|\bsp_\w+",
    re.IGNORECASE,
)


def validate_select_only(sql: str):
    """Return an error string if the query is not a single, plain SELECT; otherwise None."""
    cleaned = sql.strip()
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return "SECURITY BLOCK: Only SELECT operations are authorized on this view."
    if ";" in cleaned:
        return "SECURITY BLOCK: Multiple statements are not allowed."
    if "--" in cleaned or "/*" in cleaned:
        return "SECURITY BLOCK: SQL comments are not allowed."
    if _FORBIDDEN_SQL.search(cleaned):
        return "SECURITY BLOCK: Query contains a forbidden keyword."
    return None


# ==========================================
# 3. CORE FDE AGENT TOOLS
# ==========================================

@tool
def query_telemetry_db(sql_query: str) -> str:
    """
    Executes a SQL SELECT query against the FDE_VIEWS.VW_ACTIVE_FLEET view.
    Columns available:
    Timestamp, Latitude, Longitude, Current_Temperature_C, Cargo_Condition_Code,
    Risk_Classification, Delay_Probability, Port_Congestion_Level, Route_Risk_Index.
    Always write standard T-SQL queries.
    """
    error = validate_select_only(sql_query)
    if error:
        return error

    try:
        with get_engine().connect() as conn:
            cursor = conn.execute(text(sql_query))
            columns = list(cursor.keys())
            rows = cursor.fetchmany(10)

            if not rows:
                return "No records matched the query criteria."

            formatted_output = f"COLUMNS: {', '.join(columns)}\n"
            for row in rows:
                formatted_output += str(tuple(row)) + "\n"

            return formatted_output
    except Exception as e:
        return f"Database Error: {str(e)}"


@tool
def fetch_corridor_conditions(latitude: float, longitude: float) -> str:
    """
    Fetches real-time weather and corridor conditions from a live REST API for given GPS coordinates.
    Provides temperature, wind speed, and computed corridor congestion index.
    """
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}&longitude={longitude}&current_weather=true"
        )
        response = requests.get(url, timeout=6)
        response.raise_for_status()

        payload = response.json().get("current_weather", {})
        temp = payload.get("temperature", "N/A")
        wind = payload.get("windspeed", 0.0)

        congestion_index = 8.5 if wind > 10.0 else 2.5
        status_note = "High Transit Disruption" if wind > 10.0 else "Corridor Normal"

        return (
            f"--- LIVE CORRIDOR TELEMETRY ---\n"
            f"Target GPS: {latitude}, {longitude}\n"
            f"External Temp: {temp}°C | Wind Speed: {wind} km/h\n"
            f"Corridor Risk: {status_note} (Congestion Index: {congestion_index}/10)\n"
            f"-------------------------------"
        )
    except Exception as e:
        return f"Corridor API Communication Failure: {str(e)}"


@tool
def search_compliance_sop(query: str) -> str:
    """
    Searches enterprise Standard Operating Procedures (SOPs) indexed in the Pinecone Vector DB.
    Use this to retrieve regulatory thresholds, cold-chain breach mitigations, and rerouting rules.
    """
    try:
        matched_docs = retriever.invoke(query)
        if not matched_docs:
            return "No matching compliance clauses found."

        formatted_context = "\n\n".join(
            [
                f"[Source: {doc.metadata.get('source_file', 'SOP')} | Format: {doc.metadata.get('file_format', 'RAW')}]\n{doc.page_content}"
                for doc in matched_docs
            ]
        )
        return f"--- COMPLIANCE SOP CONTEXT ---\n{formatted_context}\n------------------------------"
    except Exception as e:
        return f"Vector Store Retrieval Error: {str(e)}"


TOOLS = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]

# ==========================================
# 4. LLM SELECTION (Gemini or OpenAI, from Agent_llm)
# ==========================================

def get_llm():
    """Return the chat model chosen by Agent_llm in .env, with tools bound."""
    if AGENT_LLM == "GEMINI":
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing from your .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,  # explicit: the library defaults to GOOGLE_API_KEY
            temperature=0,
        )
    else:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    return llm.bind_tools(TOOLS)


# ==========================================
# 5. LOCAL VERIFICATION
# ==========================================
if __name__ == "__main__":
    print("\n--- Testing Tool 1: SQL Telemetry View ---")
    print(query_telemetry_db.invoke(
        "SELECT TOP 2 Latitude, Longitude, Current_Temperature_C FROM FDE_VIEWS.VW_ACTIVE_FLEET"
    ))

    print("\n--- Testing SQL safety check ---")
    print(query_telemetry_db.invoke("SELECT 1; DROP TABLE x"))

    print("\n--- Testing Tool 2: Live Corridor API ---")
    print(fetch_corridor_conditions.invoke({"latitude": 33.77, "longitude": -118.19}))

    print("\n--- Testing Tool 3: Pinecone Vector Retrieval ---")
    print(search_compliance_sop.invoke("What are the temperature rules for fresh perishables?"))

    print("\n--- Testing LLM selection ---")
    print(f"Agent LLM: {AGENT_LLM}")
    print(type(get_llm()))
