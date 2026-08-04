"""
main.py — Sangeet Sahayak
FastAPI backend with voice WebSocket and HTTP endpoints.
"""

import base64
import logging
import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s"
)
logger = logging.getLogger(__name__)

from pipeline import SangeetPipeline
from rag_builder import build_knowledge_base


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Building knowledge base...")
    build_knowledge_base()
    logger.info("Sangeet Sahayak ready!")
    yield


app = FastAPI(
    title="Sangeet Sahayak",
    description="AI Guru for Indian Classical Music — powered by Sarvam AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SangeetPipeline()


# ── REST Endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "Sangeet Sahayak", "powered_by": "Sarvam AI"}


@app.post("/ask/voice")
async def ask_voice(
    file: UploadFile = File(...),
    language: str = Form(default="hi-IN"),
):
    """Upload voice recording → get voice response."""
    audio_bytes = await file.read()
    result = await pipeline.process(audio_bytes, language)
    return JSONResponse({
        "transcript":    result.transcript,
        "response":      result.llm_response,
        "audio_b64":     result.audio_b64,
        "latency":       result.latency,
    })


@app.post("/ask/text")
async def ask_text(question: str, language: str = "hi-IN"):
    """Text query → voice response."""
    result = await pipeline.text_query(question, language)
    return JSONResponse({
        "transcript":    result.transcript,
        "response":      result.llm_response,
        "audio_b64":     result.audio_b64,
        "latency":       result.latency,
    })


# ── WebSocket for real-time voice ─────────────────────────────────────────────

@app.websocket("/ws/voice")
async def voice_ws(ws: WebSocket):
    """
    Real-time voice conversation via WebSocket.
    Client sends: binary audio chunks
    Server sends: JSON with transcript + response + audio_b64
    """
    await ws.accept()
    session_id = str(uuid.uuid4())[:8]
    language = ws.query_params.get("language", "hi-IN")
    logger.info(f"[WS] Session {session_id} connected")

    try:
        while True:
            data = await ws.receive()

            if "bytes" in data:
                audio_bytes = data["bytes"]
                await ws.send_json({"type": "processing", "session": session_id})

                async def send_transcript(transcript: str):
                    await ws.send_json({
                        "type":       "transcript",
                        "transcript": transcript,
                        "session":    session_id,
                    })

                result = await pipeline.process(
                    audio_bytes, language, on_transcript=send_transcript
                )

                await ws.send_json({
                    "type":       "response",
                    "transcript": result.transcript,
                    "response":   result.llm_response,
                    "audio_b64":  result.audio_b64,
                    "latency":    result.latency,
                    "session":    session_id,
                })

            elif "text" in data:
                import json
                msg = json.loads(data["text"])
                if msg.get("type") == "text_query":
                    result = await pipeline.text_query(msg.get("text", ""))
                    await ws.send_json({
                        "type":       "response",
                        "transcript": result.transcript,
                        "response":   result.llm_response,
                        "audio_b64":  result.audio_b64,
                        "latency":    result.latency,
                    })

    except WebSocketDisconnect:
        logger.info(f"[WS] Session {session_id} disconnected")
    except Exception as e:
        logger.error(f"[WS] Error: {e}")
        await ws.close()


# ── Serve frontend ────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))

if os.path.exists(os.path.join(BASE_DIR, "static")):
    app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
