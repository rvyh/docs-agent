import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from graph import app as agent_graph

api = FastAPI(title="Agente de Documentos")

class ChatRequest(BaseModel):
    question: str

STEP_LABELS = {
    "retrieve": "🔍 Buscando fragmentos relevantes en PostgreSQL...",
    "grade_documents": "⚖️ Evaluando relevancia de los documentos...",
    "rewrite_query": "🔄 Reformulando búsqueda para mejorar resultados...",
    "generate": "✍️ Redactando respuesta con citas...",
}

@api.get("/", response_class=HTMLResponse)
async def serve_ui():
    return Path("index.html").read_text(encoding="utf-8")

@api.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    def event_generator():
        initial_state = {
            "question": req.question,
            "search_query": req.question,
            "documents": [],
            "answer": "",
            "retries": 0,
        }

        # Stream node-by-node execution from LangGraph
        for event in agent_graph.stream(initial_state, stream_mode="updates"):
            for node_name, state_update in event.items():
                if node_name in STEP_LABELS:
                    status_payload = {
                        "type": "status",
                        "node": node_name,
                        "message": STEP_LABELS[node_name],
                    }
                    if node_name == "rewrite_query" and "search_query" in state_update:
                        status_payload["message"] += f" ({state_update['search_query']})"
                    yield f"data: {json.dumps(status_payload, ensure_ascii=False)}\n\n"

                if node_name == "generate" and "answer" in state_update:
                    final_payload = {
                        "type": "answer",
                        "answer": state_update["answer"],
                    }
                    yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
