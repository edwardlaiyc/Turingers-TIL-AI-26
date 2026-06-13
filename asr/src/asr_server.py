"""Runs the ASR server."""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor

from asr_manager import ASRManager
from fastapi import FastAPI, Request

app = FastAPI()
manager = ASRManager()
_executor = ThreadPoolExecutor(max_workers=4)


@app.post("/asr")
async def asr(request: Request) -> dict[str, list[str]]:
    """Performs ASR on audio files.

    Args:
        request: The API request. Contains a list of audio files, encoded in
            base-64.

    Returns:
        A `dict` with a single key, `"predictions"`, mapping to a `list` of
        `str` transcriptions, in the same order as which appears in `request`.
    """
    inputs_json = await request.json()
    loop = asyncio.get_event_loop()

    async def transcribe_one(b64: str) -> str:
        try:
            audio_bytes = base64.b64decode(b64)
            return await loop.run_in_executor(_executor, manager.asr, audio_bytes)
        except Exception:
            return ""

    predictions = await asyncio.gather(
        *[transcribe_one(inst["b64"]) for inst in inputs_json["instances"]]
    )
    return {"predictions": list(predictions)}


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for the server."""
    return {"message": "health ok"}
