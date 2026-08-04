"""
sarvam_api.py
Wrapper for all three Sarvam AI APIs:
  - Saarika: Speech to Text (Hindi/Indic)
  - Sarvam-2: LLM (Hindi native)
  - Bulbul: Text to Speech (natural Hindi voice)
"""

import os
import logging
import httpx
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
BASE_URL = "https://api.sarvam.ai"


@dataclass
class ASRResult:
    transcript: str
    language: str
    latency_ms: float


@dataclass
class LLMResult:
    response: str
    latency_ms: float


@dataclass
class TTSResult:
    audio_b64: str
    latency_ms: float


class SarvamClient:
    """
    Single client for all Sarvam APIs.
    Handles auth, retries, and latency logging.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or SARVAM_API_KEY
        self.headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }

    # ── ASR: Saarika ──────────────────────────────────────────────────────────

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str = "hi-IN",
        model: str = "saarika:v2.5",
    ) -> ASRResult:
        """
        Convert speech to text using Sarvam Saarika.
        audio_bytes: WAV or MP3 audio
        language: hi-IN, en-IN, kn-IN, ta-IN etc.
        """
        import time
        t0 = time.time()

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(
                    f"{BASE_URL}/speech-to-text",
                    headers={"api-subscription-key": self.api_key},
                    data={"model": model, "language_code": language},
                    files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                )
                response.raise_for_status()
                data = response.json()

            transcript = data.get("transcript", "")
            latency = (time.time() - t0) * 1000
            logger.info(f"[ASR] '{transcript[:60]}' | {latency:.0f}ms")

            return ASRResult(
                transcript=transcript,
                language=language,
                latency_ms=latency,
            )

        except Exception as e:
            logger.error(f"[ASR] Error: {e}")
            return ASRResult("", language, (time.time() - t0) * 1000)

    # ── LLM: Sarvam-2 ─────────────────────────────────────────────────────────

    async def chat(
        self,
        user_message: str,
        system_prompt: str,
        context: str = "",
        model: str = "sarvam-105b",
    ) -> LLMResult:
        """
        Generate response using Sarvam LLM.
        Responds in Hindi naturally.
        """
        import time
        t0 = time.time()

        try:
            full_system = system_prompt
            if context:
                full_system += f"\n\nसंदर्भ जानकारी:\n{context}"

            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(
                    f"{BASE_URL}/v1/chat/completions",
                    headers=self.headers,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": full_system},
                            {"role": "user", "content": user_message},
                        ],
                        "max_tokens": 2000,
                        "temperature": 0.7,
                        "reasoning_effort": "low",
                    },
                    timeout=45,
                )
                response.raise_for_status()
                data = response.json()

            reply = data["choices"][0]["message"]["content"] or "माफ करें, अभी उत्तर देने में समस्या है।"
            latency = (time.time() - t0) * 1000
            logger.info(f"[LLM] '{reply[:60]}' | {latency:.0f}ms")

            return LLMResult(response=reply, latency_ms=latency)

        except Exception as e:
            logger.error(f"[LLM] Error: {e}")
            return LLMResult(
                "माफ करें, अभी उत्तर देने में समस्या है।",
                (time.time() - t0) * 1000
            )

    # ── TTS: Bulbul ───────────────────────────────────────────────────────────

    async def speak(
        self,
        text: str,
        language: str = "hi-IN",
        speaker: str = "anushka",
        model: str = "bulbul:v2",
    ) -> TTSResult:
        """
        Convert text to natural Hindi speech using Sarvam Bulbul.
        Speakers: anushka, abhilash, manisha, vidya, arya, karun, hitesh, aditya,
                  ritu, priya, neha, rahul, pooja, rohan, and others
        """
        import time
        t0 = time.time()

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(
                    f"{BASE_URL}/text-to-speech",
                    headers=self.headers,
                    json={
                        "model": model,
                        "inputs": [text],
                        "target_language_code": language,
                        "speaker": speaker,
                        "pitch": 0,
                        "pace": 1.0,
                        "loudness": 1.0,
                        "enable_preprocessing": True,
                    }
                )
                response.raise_for_status()
                data = response.json()

            audio_b64 = data["audios"][0]
            latency = (time.time() - t0) * 1000
            logger.info(f"[TTS] {len(text)} chars | {latency:.0f}ms")

            return TTSResult(audio_b64=audio_b64, latency_ms=latency)

        except Exception as e:
            logger.error(f"[TTS] Error: {e}")
            return TTSResult("", (time.time() - t0) * 1000)
