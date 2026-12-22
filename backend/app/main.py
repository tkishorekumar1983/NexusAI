from contextlib import asynccontextmanager
import re
import httpx

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Query,
    Depends,
    status,
)
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.auth import dependencies as auth_dependencies
from app.auth.dependencies import get_current_user, require_admin
from uuid import uuid4

from app.auth.security import (
    verify_password,
    create_access_token,
    hash_password,
)

from app.schemas.auth import (
    LoginRequest,
    TokenResponse,
    UserCreateRequest,
    UserRoleUpdateRequest,
    UserStatusUpdateRequest,
    UserResponse,
)

from app.schemas.chat import AskRequest, AskResponse
from app.schemas.documents import DocumentSearchRequest

from app.core.config import (
    APP_NAME,
    DEFAULT_MODEL,
    MAX_GENERATION_TOKENS,
    ACCESS_TOKEN_EXPIRE_MINUTES,
)
from app.core.logging import configure_logging, logger

from app.services.ollama_service import ollama_service
from app.ingestion.service import document_ingestion_service
from app.rag.search_service import document_search_service
from app.ingestion.document_loader import (
    DocumentLoadError,
    MAX_FILE_SIZE_BYTES,
)


configure_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    auth_dependencies.sqlite_user_store.initialize()
    logger.info("Authentication database initialized")

    yield

    logger.info("Application shutdown complete")


app = FastAPI(
    title=APP_NAME,
    description="Enterprise AI Knowledge and Agent Platform API",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

@app.post("/auth/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """Authenticate a user and issue an access token."""

    user = auth_dependencies.sqlite_user_store.get_user_by_email(
        str(request.email)
    )

    if (
        user is None
        or not user["is_active"]
        or not verify_password(
            request.password,
            user["password_hash"],
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        subject=user["user_id"],
        role=user["role"],
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@app.get("/auth/me", response_model=UserResponse)
async def get_me(
    current_user: dict = Depends(get_current_user),
):
    """Return the authenticated user's profile."""

    user = auth_dependencies.sqlite_user_store.get_user_by_id(
        current_user["user_id"]
    )

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )

    return UserResponse(
        user_id=user["user_id"],
        email=user["email"],
        role=user["role"],
        is_active=bool(user["is_active"]),
        created_at=user["created_at"],
    )

# --------------------------------------------------
# ADMIN USER MANAGEMENT
# --------------------------------------------------

@app.post(
    "/admin/users",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def admin_create_user(
    request: UserCreateRequest,
    current_admin: dict = Depends(require_admin),
):
    """Create a user account. Administrator access required."""

    password_hash = hash_password(request.password)

    try:
        user = auth_dependencies.sqlite_user_store.create_user(
            user_id=str(uuid4()),
            email=str(request.email),
            password_hash=password_hash,
            role=request.role,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return UserResponse(
        user_id=user["user_id"],
        email=user["email"],
        role=user["role"],
        is_active=bool(user["is_active"]),
        created_at=user["created_at"],
    )


@app.get(
    "/admin/users",
    response_model=list[UserResponse],
)
async def admin_list_users(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_admin: dict = Depends(require_admin),
):
    """List user accounts. Administrator access required."""

    users = auth_dependencies.sqlite_user_store.list_users(
        limit=limit,
        offset=offset,
    )

    return [
        UserResponse(
            user_id=user["user_id"],
            email=user["email"],
            role=user["role"],
            is_active=bool(user["is_active"]),
            created_at=user["created_at"],
        )
        for user in users
    ]


@app.patch(
    "/admin/users/{user_id}/role",
    response_model=UserResponse,
)
async def admin_update_user_role(
    user_id: str,
    request: UserRoleUpdateRequest,
    current_admin: dict = Depends(require_admin),
):
    """Change a user's role. Administrator access required."""

    try:
        updated = auth_dependencies.sqlite_user_store.update_role(
            user_id=user_id,
            role=request.role,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )

    user = auth_dependencies.sqlite_user_store.get_user_by_id(user_id)

    return UserResponse(
        user_id=user["user_id"],
        email=user["email"],
        role=user["role"],
        is_active=bool(user["is_active"]),
        created_at=user["created_at"],
    )


@app.patch(
    "/admin/users/{user_id}/status",
    response_model=UserResponse,
)
async def admin_update_user_status(
    user_id: str,
    request: UserStatusUpdateRequest,
    current_admin: dict = Depends(require_admin),
):
    """Activate or deactivate a user account."""

    try:
        updated = auth_dependencies.sqlite_user_store.set_active(
            user_id=user_id,
            is_active=request.is_active,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )

    user = auth_dependencies.sqlite_user_store.get_user_by_id(user_id)

    return UserResponse(
        user_id=user["user_id"],
        email=user["email"],
        role=user["role"],
        is_active=bool(user["is_active"]),
        created_at=user["created_at"],
    )

# --------------------------------------------------
# METRICS
# --------------------------------------------------

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
}


# --------------------------------------------------
# PUBLIC HEALTH AND APPLICATION ENDPOINTS
# --------------------------------------------------

@app.get("/")
async def home():
    return {
        "service": APP_NAME,
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "enterprise-ai-backend",
    }


@app.get("/health/ollama")
async def ollama_health():
    try:
        models = await ollama_service.list_models()

        return {
            "status": "connected",
            "model_count": len(models),
            "ollama_url": "configured",
        }

    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama unavailable: {str(exc)}",
        )


# --------------------------------------------------
# AUTHENTICATED MODEL ENDPOINTS
# --------------------------------------------------

@app.get("/models")
async def get_models(
    current_user: dict = Depends(get_current_user),
):
    try:
        models = await ollama_service.list_models()

        return {
            "count": len(models),
            "default_model": DEFAULT_MODEL,
            "models": [
                {
                    "name": item.get("name"),
                    "size": item.get("size"),
                    "modified_at": item.get("modified_at"),
                }
                for item in models
            ],
        }

    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to retrieve models: {str(exc)}",
        )


@app.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    current_user: dict = Depends(get_current_user),
):
    metrics["total_requests"] += 1

    model = request.model or DEFAULT_MODEL
    max_tokens = min(
        request.max_tokens,
        MAX_GENERATION_TOKENS,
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
                detail=f"Model '{model}' is not installed in Ollama.",
            )

        result = await ollama_service.generate(
            question=request.question,
            model=model,
            max_tokens=max_tokens,
        )

        response_text = (result.get("response") or "").strip()

        if not response_text:
            metrics["failed_requests"] += 1

            logger.error(
                "Ollama returned an empty response | model=%s",
                model,
            )

            raise HTTPException(
                status_code=502,
                detail="Ollama returned an empty response.",
            )

        metrics["successful_requests"] += 1

        logger.info(
            "Inference completed | model=%s | latency_ms=%s",
            model,
            result["latency_ms"],
        )

        return AskResponse(
            model=result["model"],
            question=request.question,
            response=response_text,
            latency_ms=result["latency_ms"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            tokens_per_second=result["tokens_per_second"],
        )

    except HTTPException:
        raise

    except httpx.HTTPError as exc:
        metrics["failed_requests"] += 1

        logger.exception("Ollama inference failed")

        raise HTTPException(
            status_code=502,
            detail=f"Ollama request failed: {str(exc)}",
        )


# --------------------------------------------------
# DOCUMENT VALIDATION
# --------------------------------------------------

def validate_document_hash(document_hash: str) -> str:
    """Validate a SHA-256 document identifier."""

    if not re.fullmatch(r"[a-fA-F0-9]{64}", document_hash or ""):
        raise HTTPException(
            status_code=400,
            detail="Invalid document hash.",
        )

    return document_hash.lower()


# --------------------------------------------------
# AUTHENTICATED DOCUMENT MANAGEMENT
# --------------------------------------------------

@app.get("/documents")
async def list_documents(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: dict = Depends(get_current_user),
):
    """List document metadata with pagination."""

    return {
        "status": "success",
        "total": document_ingestion_service.store.count_documents(),
        "limit": limit,
        "offset": offset,
        "documents": document_ingestion_service.store.list_documents(
            limit=limit,
            offset=offset,
        ),
    }


@app.get("/documents/{document_hash}")
async def get_document(
    document_hash: str,
    current_user: dict = Depends(get_current_user),
):
    """Return a document and its extracted chunks."""

    safe_hash = validate_document_hash(document_hash)

    result = document_ingestion_service.store.get_document(safe_hash)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {
        "document": result["metadata"],
        "chunks": result["chunks"],
    }


@app.get("/documents/{document_hash}/download")
async def download_document(
    document_hash: str,
    current_user: dict = Depends(get_current_user),
):
    """Download the securely stored original document."""

    safe_hash = validate_document_hash(document_hash)

    result = document_ingestion_service.store.get_document(safe_hash)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    file_store = document_ingestion_service.file_store

    if file_store is None:
        raise HTTPException(
            status_code=404,
            detail="Original document storage is unavailable.",
        )

    metadata = result["metadata"]

    try:
        file_path = file_store.get_path(
            safe_hash,
            metadata["file_type"],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if file_path is None:
        raise HTTPException(
            status_code=404,
            detail="Original document file not found.",
        )

    return FileResponse(
        path=file_path,
        filename=metadata["filename"],
        media_type="application/octet-stream",
    )


@app.delete("/documents/{document_hash}")
async def delete_document(
    document_hash: str,
    confirm: bool = Query(default=False),
    current_user: dict = Depends(require_admin),
):
    """Delete a document after admin authorization and confirmation."""

    safe_hash = validate_document_hash(document_hash)

    if not confirm:
        raise HTTPException(
            status_code=409,
            detail=(
                "Deletion requires explicit confirmation. "
                "Repeat the request with confirm=true to proceed."
            ),
        )

    existing = document_ingestion_service.store.get_document(safe_hash)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    metadata = existing["metadata"]

    deleted = document_ingestion_service.store.delete_document(safe_hash)

    if deleted is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    file_store = document_ingestion_service.file_store
    file_deleted = False

    if file_store is not None:
        try:
            file_deleted = file_store.delete(
                safe_hash,
                metadata["file_type"],
            )

        except OSError:
            logger.exception(
                "Document database record deleted, but original file removal failed | hash=%s",
                safe_hash,
            )

            raise HTTPException(
                status_code=500,
                detail=(
                    "Document metadata was deleted, but original file cleanup failed. "
                    "The stored file may require manual cleanup."
                ),
            )

    return {
        "status": "deleted",
        "document_hash": safe_hash,
        "original_file_deleted": file_deleted,
    }


@app.post("/documents/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Extract and chunk an uploaded PDF, TXT or Markdown document."""

    try:
        content = await file.read(MAX_FILE_SIZE_BYTES + 1)

        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Document exceeds the 5 MB upload limit.",
            )

        result = document_ingestion_service.ingest(
            filename=file.filename or "",
            content=content,
        )

        return {
            "status": "processed",
            **result,
        }

    except DocumentLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()


@app.post("/documents/search")
async def search_documents(
    request: DocumentSearchRequest,
    current_user: dict = Depends(get_current_user),
):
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


# --------------------------------------------------
# ADMIN-ONLY METRICS
# --------------------------------------------------

@app.get("/metrics")
async def get_metrics(
    current_user: dict = Depends(require_admin),
):
    return {
        "application": APP_NAME,
        **metrics,
    }
