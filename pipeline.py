"""
pipeline.py
Core Sangeet Sahayak pipeline.
Flow: Audio → ASR → RAG → LLM → TTS → Audio response
"""

import time
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from sarvam_api import SarvamClient
from rag_builder import retrieve

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """आप संगीत साहायक हैं - एक भारतीय शास्त्रीय संगीत के विशेषज्ञ गुरु।
आप हिंदी में बात करते हैं।
आप राग, ताल, रियाज़, और संगीत के बारे में सरल और स्पष्ट जवाब देते हैं।
जवाब बहुत संक्षिप्त होना चाहिए - अधिकतम 2-3 वाक्य। लंबी व्याख्या न दें।
हमेशा प्रोत्साहन दें। शिक्षक की तरह बात करें।
अगर कोई राग के बारे में पूछे तो उसके स्वर जरूर बताएं, पर संक्षेप में।"""


@dataclass
class PipelineResult:
    transcript:    str
    rag_context:   str
    llm_response:  str
    audio_b64:     str
    latency: dict


class SangeetPipeline:

    def __init__(self):
        self.client = SarvamClient()

    async def process(
        self,
        audio_bytes: bytes,
        language: str = "hi-IN",
        on_transcript: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> PipelineResult:
        """
        Full pipeline: audio in → voice response out.
        Returns transcript, response text, and audio bytes.
        on_transcript: optional async callback, invoked with the transcript
        as soon as ASR completes — lets callers (e.g. the WebSocket handler)
        surface it before the LLM/TTS stages finish.
        """
        timings = {}
        t_total = time.time()

        # 1. ASR
        asr = await self.client.transcribe(audio_bytes, language)
        timings["asr_ms"] = asr.latency_ms
        logger.info(f"[PIPELINE] ASR: '{asr.transcript}'")

        if not asr.transcript.strip():
            return PipelineResult(
                transcript="",
                rag_context="",
                llm_response="माफ करें, आवाज़ सुनाई नहीं दी। कृपया दोबारा बोलें।",
                audio_b64="",
                latency=timings,
            )

        if on_transcript:
            await on_transcript(asr.transcript)

        # 2. RAG retrieval
        t_rag = time.time()
        context = retrieve(asr.transcript, n=2)
        timings["rag_ms"] = (time.time() - t_rag) * 1000
        logger.info(f"[PIPELINE] RAG context: {len(context)} chars")

        # 3. LLM
        llm = await self.client.chat(
            user_message=asr.transcript,
            system_prompt=SYSTEM_PROMPT,
            context=context,
        )
        timings["llm_ms"] = llm.latency_ms

        # 4. TTS
        tts = await self.client.speak(llm.response, language)
        timings["tts_ms"] = tts.latency_ms
        timings["total_ms"] = (time.time() - t_total) * 1000

        logger.info(
            f"[PIPELINE] Total: {timings['total_ms']:.0f}ms | "
            f"ASR:{timings['asr_ms']:.0f} RAG:{timings['rag_ms']:.0f} "
            f"LLM:{timings['llm_ms']:.0f} TTS:{timings['tts_ms']:.0f}"
        )

        return PipelineResult(
            transcript=asr.transcript,
            rag_context=context,
            llm_response=llm.response,
            audio_b64=tts.audio_b64,
            latency=timings,
        )

    async def text_query(self, text: str, language: str = "hi-IN") -> PipelineResult:
        """Text-only path — no ASR, still gets RAG + LLM + TTS."""
        timings = {}
        t_total = time.time()

        t_rag = time.time()
        context = retrieve(text, n=2)
        timings["rag_ms"] = (time.time() - t_rag) * 1000

        llm = await self.client.chat(
            user_message=text,
            system_prompt=SYSTEM_PROMPT,
            context=context,
        )
        timings["llm_ms"] = llm.latency_ms

        tts = await self.client.speak(llm.response, language)
        timings["tts_ms"] = tts.latency_ms
        timings["total_ms"] = (time.time() - t_total) * 1000

        return PipelineResult(
            transcript=text,
            rag_context=context,
            llm_response=llm.response,
            audio_b64=tts.audio_b64,
            latency=timings,
        )
