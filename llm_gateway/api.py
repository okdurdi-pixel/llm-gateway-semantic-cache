"""Optional FastAPI adapter. The core gateway has zero dependencies;
this module is only importable if fastapi is installed
(``pip install -r requirements.txt``).

    uvicorn llm_gateway.api:app --port 8000
    curl -s localhost:8000/complete -H 'content-type: application/json' \
         -d '{"prompt": "Explain rate limiting"}'
    curl -s localhost:8000/metrics
"""
from __future__ import annotations

import os

from .gateway import GatewayError, LLMGateway
from .models import OpenAIProvider

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import PlainTextResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI adapter requires: pip install -r requirements.txt") from exc


def _build_gateway() -> LLMGateway:
    if os.environ.get("OPENAI_API_KEY"):
        return LLMGateway(provider=OpenAIProvider())
    return LLMGateway()  # mock provider, no keys needed


gateway = _build_gateway()
app = FastAPI(title="LLM Gateway + Semantic Cache")


class CompleteRequest(BaseModel):
    prompt: str
    tenant: str = "default"
    strategy: str = "balanced"
    system: str = ""


@app.post("/complete")
def complete(req: CompleteRequest):
    try:
        resp = gateway.complete(req.prompt, tenant=req.tenant,
                                strategy=req.strategy, system=req.system)
    except (GatewayError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return vars(resp)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return gateway.metrics_text()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "cache_entries": len(gateway.cache)}
