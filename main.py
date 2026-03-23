import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from supabase import create_client, Client
import httpx
import openai
from dotenv import load_dotenv
import mysql.connector

load_dotenv()

app = FastAPI()

# ================== Supabase Client ==================
supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
)

# ================== MySQL Client (optional) ==================
mysql_config = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASS"),
    "database": os.getenv("DB_NAME"),
}
mysql_conn = None
if all(mysql_config.values()):
    mysql_conn = mysql.connector.connect(**mysql_config)

# ================== API Keys ==================
DEEPSEEK_KEYS = [k for k in os.getenv("DEEPSEEK_API_KEYS", "").split(",") if k]
SAMBANOVA_KEYS = [k for k in os.getenv("SAMBANOVA_API_KEYS", "").split(",") if k]
GROQ_KEYS = [k for k in os.getenv("GROQ_API_KEYS", "").split(",") if k]
SERPER_KEYS = [k for k in os.getenv("SERPER_API_KEYS", "").split(",") if k]
TAVILY_KEYS = [k for k in os.getenv("TAVILY_API_KEYS", "").split(",") if k]
OPENAI_EMBEDDING_KEY = os.getenv("OPENAI_EMBEDDING_API_KEY")
E2B_API_KEY = os.getenv("E2B_API_KEY")
WEBSITE_API_URL = os.getenv("WEBSITE_API_URL", "https://epoch-education.gt.tc/api.php")

# ================== Models ==================
class ChatRequest(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None
    model: str = "deepseek-chat"

class ExtractRequest(BaseModel):
    session_id: str
    user_id: str

# ================== Helper Functions ==================
async def get_embedding(text: str) -> List[float]:
    """Get embedding via OpenAI (text-embedding-3-small)"""
    client = openai.OpenAI(api_key=OPENAI_EMBEDDING_KEY)
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return resp.data[0].embedding

async def call_llm(messages: List[Dict], model: str = "deepseek-chat", temperature: float = 0.7, tools: List = None):
    """Call LLM with fallback across providers (simplified: only deepseek for now)"""
    # For brevity, we use deepseek with the first key.
    # You can expand to other providers later.
    if not DEEPSEEK_KEYS:
        raise Exception("No DeepSeek API key")
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {DEEPSEEK_KEYS[0]}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "tools": tools or []
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]

async def search_web(query: str) -> List[Dict]:
    """Web search using Serper with fallback keys"""
    for key in SERPER_KEYS:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": key, "Content-Type": "application/json"},
                    json={"q": query}
                )
                data = resp.json()
                if data.get("organic"):
                    return data["organic"]
        except:
            continue
    return []

async def retrieve_notes(user_id: str, query: str) -> List[Dict]:
    """Retrieve memories via vector search"""
    embedding = await get_embedding(query)
    result = supabase.rpc("match_memories", {
        "query_embedding": embedding,
        "user_id": user_id,
        "match_threshold": 0.7,
        "match_count": 5
    }).execute()
    return result.data

async def execute_code(instructions: str) -> Dict:
    """Run Python code via E2B (placeholder)"""
    if not E2B_API_KEY:
        return {"stdout": "Code execution not configured", "stderr": ""}
    # For real implementation, call E2B API
    # We'll skip full E2B integration here for brevity
    return {"stdout": "Code execution not implemented", "stderr": ""}

async def fetch_website_data(action: str, token: str, subject: str = None, chapter: str = None) -> Any:
    """Fetch data from your website PHP API"""
    url = WEBSITE_API_URL
    params = {"action": action}
    if subject:
        params["subject"] = subject
    if chapter:
        params["chapter"] = chapter
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, params=params, headers=headers)
        data = resp.json()
        if data.get("status") != "success":
            raise Exception(data.get("message", "API error"))
        return data["data"]

async def execute_tool(tool_call: Dict, user_id: str, website_token: str) -> Any:
    name = tool_call["function"]["name"]
    args = json.loads(tool_call["function"]["arguments"])
    if name == "web_search":
        return await search_web(args["query"])
    elif name == "retrieve_notes":
        return await retrieve_notes(user_id, args["query"])
    elif name == "python_code":
        return await execute_code(args["instructions"])
    elif name == "website_data":
        return await fetch_website_data(args["action"], website_token, args.get("subject"), args.get("chapter"))
    else:
        raise Exception(f"Unknown tool: {name}")

# ================== Memory Extraction ==================
async def extract_memories_from_session(session_id: str, user_id: str):
    """Background job to extract facts from a conversation and update user_memories"""
    # Get conversation messages
    messages = supabase.table("chat_messages").select("*").eq("session_id", session_id).order("created_at").execute()
    if not messages.data or len(messages.data) < 2:
        return
    # Get existing memories
    existing = supabase.table("user_memories").select("id, fact_text").eq("user_id", user_id).execute()
    # Build prompt
    prompt = f"""You are a memory manager. Given the conversation and existing facts, output JSON with "create" and "delete" lists.
Existing Facts:
{json.dumps(existing.data, indent=2)}

Conversation:
{'\n'.join(f"{m['role']}: {m['content']}" for m in messages.data)}

Return only valid JSON.
"""
    # Call LLM
    response = await call_llm([{"role": "user", "content": prompt}])
    try:
        parsed = json.loads(response["content"])
    except:
        return
    # Insert new facts
    for fact in parsed.get("create", []):
        embedding = await get_embedding(fact)
        supabase.table("user_memories").insert({
            "user_id": user_id,
            "fact_text": fact,
            "embedding": embedding
        }).execute()
    # Delete outdated facts
    for fact_id in parsed.get("delete", []):
        supabase.table("user_memories").delete().eq("id", fact_id).execute()

# ================== Main Chat Endpoint ==================
@app.post("/chat")
async def chat(req: ChatRequest):
    # 1. Get user profile and settings
    profile = supabase.table("epoch_profiles").select("*").eq("id", req.user_id).execute()
    if not profile.data:
        raise HTTPException(404, "User not found")
    website_token = profile.data[0].get("website_api_token")
    settings = supabase.table("user_settings").select("custom_instructions").eq("user_id", req.user_id).execute()
    custom_instruction = settings.data[0].get("custom_instructions") if settings.data else ""

    # 2. Get or create session
    if req.session_id:
        session_check = supabase.table("chat_sessions").select("*").eq("id", req.session_id).eq("user_id", req.user_id).execute()
        if not session_check.data:
            raise HTTPException(400, "Invalid session")
        session_id = req.session_id
    else:
        new_session = supabase.table("chat_sessions").insert({
            "user_id": req.user_id,
            "title": req.message[:100]
        }).execute()
        session_id = new_session.data[0]["id"]

    # 3. Load conversation history
    history = supabase.table("chat_messages").select("role, content").eq("session_id", session_id).order("created_at").execute()

    # 4. Retrieve memories
    memories = await retrieve_notes(req.user_id, req.message)
    memory_context = ""
    if memories:
        memory_context = "Your memory system retrieved the following memories about me based on our previous conversations. Ignore them if they are not relevant to the query.\n<retrieved_memories>\n" + "\n".join(f"- {m['fact_text']}" for m in memories) + "\n</retrieved_memories>"

    # 5. Build messages for LLM
    system_prompt = f"You are Epoch AI, a smart, curious, empathetic and helpful personal assistant. Today is {datetime.now().strftime('%A, %Y-%m-%d')} in UTC.\n"
    if custom_instruction:
        system_prompt += f"\n# Additional Instructions from User\n{custom_instruction}"
    messages = [{"role": "system", "content": system_prompt}]
    if memory_context:
        messages.append({"role": "user", "content": memory_context})
    for msg in history.data:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": req.message})

    # 6. Tools definition
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the internet for current information",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "retrieve_notes",
                "description": "Search user's personal notes and documents",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "python_code",
                "description": "Write and execute Python code to solve problems",
                "parameters": {
                    "type": "object",
                    "properties": {"instructions": {"type": "string"}},
                    "required": ["instructions"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "website_data",
                "description": "Fetch data from the Epoch website",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["user","notices","materials","videos","quiz","all_quiz_chapters"]},
                        "subject": {"type": "string"},
                        "chapter": {"type": "string"}
                    },
                    "required": ["action"]
                }
            }
        }
    ]

    # 7. Research loop (max 5 iterations)
    current_query = req.message
    iterations = []
    MAX_ITERATIONS = 5
    final_answer = ""

    for i in range(MAX_ITERATIONS):
        # Get tool calls from LLM
        llm_message = await call_llm(messages, model=req.model, tools=tools)
        tool_calls = llm_message.get("tool_calls")
        if not tool_calls:
            # No tool calls – final answer
            final_answer = llm_message.get("content", "")
            break

        # Execute tools in parallel
        results = await asyncio.gather(*[
            execute_tool(tc, req.user_id, website_token) for tc in tool_calls
        ])
        # Summarize results
        summary = f"Results: {json.dumps(results)}"
        iterations.append({"tools": tool_calls, "summary": summary})
        # Update messages for next iteration
        messages.append({"role": "assistant", "content": json.dumps(tool_calls)})
        messages.append({"role": "user", "content": f"Results: {json.dumps(results)}\nSummary: {summary}\nWhat next?"})
        current_query = summary

    if not final_answer and i == MAX_ITERATIONS - 1:
        # Max iterations reached, generate final answer
        final_prompt = f"Based on the following research, provide a final answer to the user's question: \"{req.message}\".\n\nResearch:\n{json.dumps(iterations)}"
        final_response = await call_llm([{"role": "user", "content": final_prompt}])
        final_answer = final_response["content"]

    # 8. Save messages
    supabase.table("chat_messages").insert([
        {"session_id": session_id, "role": "user", "content": req.message},
        {"session_id": session_id, "role": "assistant", "content": final_answer}
    ]).execute()

    # 9. Trigger memory extraction in background (fire and forget)
    # We'll schedule it via a separate endpoint
    # For now, we just return

    return {
        "response": final_answer,
        "session_id": session_id
    }

# ================== Memory Extraction Endpoint (for cron) ==================
@app.post("/extract_memories")
async def extract_memories_webhook(req: ExtractRequest):
    """Call this endpoint periodically to extract memories for a session"""
    await extract_memories_from_session(req.session_id, req.user_id)
    return {"status": "ok"}

# ================== Health Check ==================
@app.get("/health")
async def health():
    return {"status": "healthy"}
