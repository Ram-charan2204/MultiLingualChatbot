import os
import re
import json
from typing import Optional, Dict, Any, List, Tuple
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import httpx

# LLM: Gemini official SDK
from google import genai
from google.genai.types import GenerateContentConfig

# Optional local TTS
from gtts import gTTS

load_dotenv()

# ----- ENV VARS -----
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is required (Gemini API key)")

GOOGLE_TRANSLATE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY")
if not GOOGLE_TRANSLATE_API_KEY:
    raise RuntimeError("GOOGLE_TRANSLATE_API_KEY is required (Google Translate API key)")

CORE_LANG = os.getenv("CORE_LANG", "en")  # internal processing language
ALLOW_TTS = os.getenv("ALLOW_TTS", "true").lower() == "true"

# Initialize Gemini client
gemini_client = genai.Client()

# ----- FASTAPI APP -----
app = FastAPI(title="Multilingual Agentic Chatbot", version="1.0.1")

# Enable CORS (for Next.js frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # better: ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static dir for audio files
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------- Schemas ----------
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    text: Optional[str] = Field(None, description="User text input")
    audio_b64: Optional[str] = Field(None, description="Base64-encoded audio for STT")
    preferred_lang: Optional[str] = Field(None, description="Optional user locale like 'hi', 'ta'")
    history: List[Message] = Field(default_factory=list, description="Minimal history in user language")
    tts: bool = Field(default=False, description="Return TTS audio")

class ChatResponse(BaseModel):
    lang: str
    text: str
    intent: Optional[Dict[str, Any]] = None
    audio_file: Optional[str] = None

# ---------- Agents ----------
def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())

async def stt_transcribe(audio_b64: str) -> str:
    raise HTTPException(
        status_code=501,
        detail="STT not configured; provide 'text' or integrate an STT provider."
    )

async def input_processing_agent(text: Optional[str], audio_b64: Optional[str]) -> str:
    if text and text.strip():
        return clean_text(text)
    if audio_b64:
        transcript = await stt_transcribe(audio_b64)
        return clean_text(transcript)
    raise HTTPException(status_code=400, detail="No text or audio provided")

async def detect_language(text: str) -> str:
    url = "https://translation.googleapis.com/language/translate/v2/detect"
    params = {"key": GOOGLE_TRANSLATE_API_KEY, "q": text}
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(url, params=params)
        r.raise_for_status()
        data = r.json()
    try:
        return data["data"]["detections"][0][0]["language"]
    except Exception:
        raise HTTPException(status_code=500, detail=f"Unexpected detect payload: {data}")

async def translate(text: str, target: str, source: Optional[str] = None) -> str:
    url = "https://translation.googleapis.com/language/translate/v2"
    params = {"key": GOOGLE_TRANSLATE_API_KEY, "q": text, "target": target}
    if source:
        params["source"] = source
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(url, params=params)
        r.raise_for_status()
        data = r.json()
    try:
        return data["data"]["translations"][0]["translatedText"]
    except Exception:
        raise HTTPException(status_code=500, detail=f"Unexpected translate payload: {data}")

async def translation_agent_to_en(user_text: str, preferred: Optional[str]) -> Tuple[str, str]:
    user_lang = preferred or await detect_language(user_text)
    if user_lang != CORE_LANG:
        en_text = await translate(user_text, target=CORE_LANG, source=user_lang)
    else:
        en_text = user_text
    return user_lang, en_text

INTENT_PROMPT = """You are a precise NLU engine. Extract the user's intent and entities as JSON with keys:
- intent
- entities
- confidence
Return ONLY valid JSON.

User text:
"""

async def nlp_agent_intent_entities(en_text: str) -> Dict[str, Any]:
    contents = [
        {"role": "user", "parts": [{"text": "You are an intent extractor. Return only JSON with keys: intent, entities, confidence."}]},
        {"role": "user", "parts": [{"text": INTENT_PROMPT + en_text}]},
    ]
    cfg = GenerateContentConfig(temperature=0.0)
    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=contents, config=cfg
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini NLU error: {e}")

    raw = getattr(resp, "text", "") or ""
    try:
        return json.loads(raw)
    except Exception:
        return {"intent": "unknown", "entities": {}, "confidence": 0.0, "raw": raw}


def rule_based_responder(intent: str, entities: Dict[str, Any]) -> Optional[str]:
    i = (intent or "").lower()
    if i in {"greeting", "hello"}:
        return "Hello! How can I help today?"
    if i in {"thanks", "thank_you"}:
        return "You're welcome! Is there anything else needed?"
    return None

SYSTEM_ASSISTANT = (
    "You are a concise, helpful assistant. Keep answers short and clear in English. "
    "If needed, ask one clarifying question."
)

async def llm_responder(en_text: str, intent_info: Dict[str, Any]) -> str:
    contents = [
        {"role": "user", "parts": [{"text": SYSTEM_ASSISTANT}]},
        {"role": "user", "parts": [{"text": en_text}]},
        {"role": "user", "parts": [{"text": f"Intent JSON: {json.dumps(intent_info)}"}]},
    ]
    cfg = GenerateContentConfig(temperature=0.3)
    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=contents, config=cfg
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini generation error: {e}")

    return getattr(resp, "text", "") or "I’m sorry, I couldn’t generate a response."


async def response_generation_agent(en_text: str, intent_info: Dict[str, Any]) -> str:
    rb = rule_based_responder(intent_info.get("intent", ""), intent_info.get("entities", {}) or {})
    if rb:
        return rb
    return await llm_responder(en_text, intent_info)

async def translation_agent_from_en(answer_en: str, user_lang: str) -> str:
    if user_lang == CORE_LANG:
        return answer_en
    return await translate(answer_en, target=user_lang, source=CORE_LANG)

def tts_agent(text: str, lang: str) -> Optional[str]:
    if not ALLOW_TTS:
        return None
    try:
        out_path = os.path.join("static", "response_tts.mp3")
        audio = gTTS(text=text, lang=(lang if len(lang) == 2 else "en"))
        audio.save(out_path)
        return "response_tts.mp3"
    except Exception:
        try:
            out_path = os.path.join("static", "response_tts.mp3")
            audio = gTTS(text=text, lang="en")
            audio.save(out_path)
            return "response_tts.mp3"
        except Exception:
            return None

# ---------- Pipeline ----------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    user_text = await input_processing_agent(req.text, req.audio_b64)
    user_lang, en_text = await translation_agent_to_en(user_text, req.preferred_lang)
    intent_info = await nlp_agent_intent_entities(en_text)
    answer_en = await response_generation_agent(en_text, intent_info)
    answer_localized = await translation_agent_from_en(answer_en, user_lang)
    audio_file = tts_agent(answer_localized, user_lang) if req.tts else None

    return ChatResponse(
        lang=user_lang,
        text=answer_localized,
        intent=intent_info,
        audio_file=(f"static/{audio_file}" if audio_file else None),
    )

@app.get("/health")
async def health():
    return {"ok": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
