import time
import httpx

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import APP_NAME, DEFAULT_MODEL, MAX_GENERATION_TOKENS
from app.core.logging import configure_logging, logger
from app.schemas.chat import AskRequest, AskResponse
from app.schemas.documents import DocumentSearchRequest
from app.services.ollama_service import ollama_service
from app.ingestion.service import document_ingestion_service
from app.rag.search_service import document_search_service
from app.ingestion.document_loader import DocumentLoadError, MAX_FILE_SIZE_BYTES

configure_logging()

app = FastAPI(
    title=APP_NAME,
    description="Enterprise AI Knowledge and Agent Platform API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0
}

@app.get("/")
async def home():
    return {
        "service": APP_NAME,
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "enterprise-ai-backend"
    }

@app.get("/health/ollama")
async def ollama_health():
    try:
        models = await ollama_service.list_models()

        return {
            "status": "connected",
            "model_count": len(models),
            "ollama_url": "configured"
        }

    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama unavailable: {str(exc)}"
        )

@app.get("/models")
async def get_models():
    try:
        models = await ollama_service.list_models()

        return {
            "count": len(models),
            "default_model": DEFAULT_MODEL,
            "models": [
                {
                    "name": item.get("name"),
                    "size": item.get("size"),
                    "modified_at": item.get("modified_at")
                }
                for item in models
            ]
        }

    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to retrieve models: {str(exc)}"
        )

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):

    metrics["total_requests"] += 1

    model = request.model or DEFAULT_MODEL
    max_tokens = min(
        request.max_tokens,
        MAX_GENERATION_TOKENS
    )

    try:
        available_models = await ollama_service.list_models()

        installed = {
            item.get("name")
            for item in available_models
        }

        if model not in installed:
            metrics["failed_requests"] += 1

            raise HTTPException(
                status_code=400,
                detail=f"Model '{model}' is not installed in Ollama."
            )

        result = await ollama_service.generate(
            question=request.question,
            model=model,
            max_tokens=max_tokens
        )

        response_text = (result.get("response") or "").strip()

        if not response_text:
            metrics["failed_requests"] += 1
            logger.error(
                "Ollama returned an empty response | model=%s",
                model
            )
            raise HTTPException(
                status_code=502,
                detail="Ollama returned an empty response."
            )

        metrics["successful_requests"] += 1

        logger.info(
            "Inference completed | model=%s | latency_ms=%s",
            model,
            result["latency_ms"]
        )

        return AskResponse(
            model=result["model"],
            question=request.question,
            response=response_text,
            latency_ms=result["latency_ms"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            tokens_per_second=result["tokens_per_second"]
        )

    except HTTPException:
        raise

    except httpx.HTTPError as exc:
        metrics["failed_requests"] += 1

        logger.exception("Ollama inference failed")

        raise HTTPException(
            status_code=502,
            detail=f"Ollama request failed: {str(exc)}"
        )


@app.post("/documents/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Extract and chunk an uploaded PDF, TXT or Markdown document."""

    try:
        content = await file.read(MAX_FILE_SIZE_BYTES + 1)

        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Document exceeds the 5 MB upload limit."
            )

        result = document_ingestion_service.ingest(
            filename=file.filename or "",
            content=content
        )

        return {
            "status": "processed",
            **result
        }

    except DocumentLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    finally:
        await file.close()


@app.post("/documents/search")
async def search_documents(request: DocumentSearchRequest):
    """Search ingested documents and return relevant text chunks."""
    try:
        results = document_search_service.search(
            query=request.query,
            top_k=request.top_k,
        )

        return {
            "status": "success",
            "query": request.query,
            "result_count": len(results),
            "results": results,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

@app.get("/metrics")
async def get_metrics():
    return {
        "application": APP_NAME,
        **metrics
    }
