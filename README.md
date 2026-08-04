# 🎵 संगीत साहायक — Sangeet Sahayak
### AI Guru for Indian Classical Music | Built on Sarvam AI

---

## The Problem

50 million Indian classical music learners. Fewer than 500,000 qualified gurus.

Most learners practice alone — with no feedback, no guidance, no way to ask "am I singing this raga correctly?" at 11pm when the doubt strikes.

---

## The Solution

Sangeet Sahayak is an AI music guru that listens, understands, and responds — in Hindi, in real time.

Speak your question. Hear the answer from your guru.

```
User speaks Hindi → Saarika ASR transcribes
                  → RAG retrieves raga/taal knowledge  
                  → Sarvam-2 generates Hindi guidance
                  → Bulbul speaks back naturally
```

---

## Why This Wins

**Domain expertise you can't fake:**
Built by a trained classical vocalist (Priyal Rathore — Khayal, Bhajans, 15 years of riyaz). Every piece of knowledge in this system comes from lived experience, not Wikipedia.

**Full Sarvam stack:**
- Saarika v2 for accurate Hindi/Hinglish ASR
- Sarvam-2 for native Hindi reasoning
- Bulbul for natural voice response
- All three together = a conversation, not a search

**Real India use case:**
Works in Hindi, Kannada, Tamil, Telugu. Serves learners in Tier 2 and Tier 3 cities who can't afford or access a guru.

---

## Tech Stack

```
Frontend:   HTML/JS with Web Audio API (mic capture)
Backend:    FastAPI + WebSocket (real-time voice)
RAG:        ChromaDB + sentence-transformers
APIs:       Sarvam Saarika + Sarvam-2 + Bulbul
Deploy:     GCP Cloud Run
```

---

## Demo Flow

1. Open auviaengine.com/sangeet (or localhost:8000)
2. Select language (Hindi, Kannada, Tamil, Telugu)
3. Press mic button → ask about a raga in Hindi
4. Hear the guru's response in natural Hindi voice
5. Try the suggestions: "राग यमन कैसे गाएं?"

---

## Built By

**Priyal Rathore** — AI Engineer & Trained Classical Vocalist
- 1 year building production AI systems (LangGraph, RAG, GCP Cloud Run)
- Classical vocalist (Khayal, Bhajans)
- Built this because I AM the target user

auviaengine.com | priyal@auviaengine.com

---

## Run Locally

```bash
git clone <repo>
cd sangeet_sahayak
pip install -r requirements.txt

cp .env.example .env
# Add your SARVAM_API_KEY

python rag_builder.py   # Build knowledge base (once)
uvicorn main:app --reload --port 8000

# Open http://localhost:8000
```

---

## What's Next

- Raga identification from humming
- Personalized practice plans
- Progress tracking across sessions
- Regional language expansion (Marathi, Bengali, Gujarati)
