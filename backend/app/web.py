
import secrets
import hmac
import re
from pathlib import Path

import httpx

from fastapi import (
    APIRouter,
    Depends,
    Form,
    Request,
    UploadFile,
    File,
    HTTPException,
    status,
)

from fastapi.responses import (
    HTMLResponse,
    RedirectResponse,
    FileResponse,
)
from fastapi.templating import Jinja2Templates
from jwt import InvalidTokenError

from app.auth.security import (
    create_access_token,
    decode_access_token,
    verify_password,
)

from app.auth.store import sqlite_user_store

from app.core.config import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    WEB_COOKIE_SECURE,
    DEFAULT_MODEL,
    MAX_GENERATION_TOKENS,
)

from app.services.ollama_service import ollama_service
from app.rag.store import document_store as sqlite_document_store
from app.ingestion.service import document_ingestion_service
from app.ingestion.document_loader import (
    DocumentLoadError,
    MAX_FILE_SIZE_BYTES,
)
from app.rag.search_service import document_search_service


BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

router = APIRouter(tags=["Web Interface"])

SESSION_COOKIE_NAME = "enterprise_ai_session"
CSRF_COOKIE_NAME = "enterprise_ai_csrf"


# --------------------------------------------------
# CSRF AND AUTHENTICATION HELPERS
# --------------------------------------------------

def create_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def valid_csrf_token(
    request: Request,
    submitted_token: str,
) -> bool:
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)

    if not cookie_token or not submitted_token:
        return False

    return hmac.compare_digest(
        cookie_token,
        submitted_token,
    )


def set_csrf_cookie(response, token: str):
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=token,
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        httponly=False,
        secure=WEB_COOKIE_SECURE,
        samesite="lax",
        path="/",
    )


def get_web_user(request: Request):
    """Validate browser session and retrieve active user."""

    token = request.cookies.get(SESSION_COOKIE_NAME)

    if not token:
        return None

    try:
        payload = decode_access_token(token)
    except InvalidTokenError:
        return None

    user = sqlite_user_store.get_user_by_id(
        payload["sub"]
    )

    if user is None or not user["is_active"]:
        return None

    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "role": user["role"],
        "is_active": bool(user["is_active"]),
    }


def require_web_user(request: Request):
    return get_web_user(request)


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@router.get(
    "/login",
    response_class=HTMLResponse,
)
async def login_page(request: Request):

    user = get_web_user(request)

    if user:
        return RedirectResponse(
            url="/dashboard",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    csrf_token = create_csrf_token()

    response = templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "error": None,
            "csrf_token": csrf_token,
        },
    )

    set_csrf_cookie(response, csrf_token)

    response.headers["Cache-Control"] = "no-store"

    return response


@router.post(
    "/login",
    response_class=HTMLResponse,
)
async def browser_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    csrf_token: str = Form(...),
):
    """Authenticate browser user with CSRF validation."""

    if not valid_csrf_token(request, csrf_token):
        return HTMLResponse(
            content="Invalid or missing CSRF token. Reload the login page.",
            status_code=status.HTTP_403_FORBIDDEN,
            headers={"Cache-Control": "no-store"},
        )

    user = sqlite_user_store.get_user_by_email(
        email.strip().lower()
    )

    if (
        user is None
        or not user["is_active"]
        or not verify_password(
            password,
            user["password_hash"],
        )
    ):
        new_csrf_token = create_csrf_token()

        response = templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "error": "Invalid email or password.",
                "csrf_token": new_csrf_token,
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

        set_csrf_cookie(response, new_csrf_token)

        response.headers["Cache-Control"] = "no-store"

        return response

    token = create_access_token(
        subject=user["user_id"],
        role=user["role"],
    )

    new_csrf_token = create_csrf_token()

    response = RedirectResponse(
        url="/dashboard",
        status_code=status.HTTP_303_SEE_OTHER,
    )

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        httponly=True,
        secure=WEB_COOKIE_SECURE,
        samesite="lax",
        path="/",
    )

    set_csrf_cookie(response, new_csrf_token)

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

@router.get(
    "/dashboard",
    response_class=HTMLResponse,
)
async def dashboard(
    request: Request,
    user: dict | None = Depends(require_web_user),
):

    if user is None:
        return RedirectResponse(
            url="/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    document_count = sqlite_document_store.count_documents_for_user(
        user_id=user["user_id"],
        is_admin=user["role"] == "admin",
    )

    models = []
    ollama_status = "Unavailable"

    try:
        models = await ollama_service.list_models()
        ollama_status = "Connected"

    except (httpx.HTTPError, ValueError):
        ollama_status = "Unavailable"

    csrf_token = request.cookies.get(CSRF_COOKIE_NAME)

    if not csrf_token:
        csrf_token = create_csrf_token()

    response = templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "user": user,
            "document_count": document_count,
            "models": models,
            "model_count": len(models),
            "ollama_status": ollama_status,
            "csrf_token": csrf_token,
            "active_page": "dashboard",
            "page_section": "overview",
        },
    )

    if not request.cookies.get(CSRF_COOKIE_NAME):
        set_csrf_cookie(response, csrf_token)

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

@router.post("/logout")
async def browser_logout(
    request: Request,
    csrf_token: str = Form(...),
):

    if not valid_csrf_token(request, csrf_token):
        return HTMLResponse(
            content="Invalid or missing CSRF token.",
            status_code=status.HTTP_403_FORBIDDEN,
            headers={"Cache-Control": "no-store"},
        )

    response = RedirectResponse(
        url="/login",
        status_code=status.HTTP_303_SEE_OTHER,
    )

    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=WEB_COOKIE_SECURE,
        samesite="lax",
    )

    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path="/",
        secure=WEB_COOKIE_SECURE,
        samesite="lax",
    )

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# DOCUMENT LIBRARY
# --------------------------------------------------

@router.get(
    "/workspace/documents",
    response_class=HTMLResponse,
)
async def documents_page(
    request: Request,
    query: str = "",
    user: dict | None = Depends(require_web_user),
):

    if user is None:
        return RedirectResponse(
            "/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    store = document_ingestion_service.store

    documents = store.list_documents_for_user(
        user_id=user["user_id"],
        is_admin=user["role"] == "admin",
        limit=100,
        offset=0,
    )

    search_results = []
    search_error = None

    if query.strip():
        try:
            search_results = document_search_service.search(
                query=query.strip(),
                top_k=10,
                user_id=user["user_id"],
                is_admin=user["role"] == "admin",
            )

        except ValueError as exc:
            search_error = str(exc)

    csrf_token = request.cookies.get(CSRF_COOKIE_NAME)

    if not csrf_token:
        csrf_token = create_csrf_token()

    response = templates.TemplateResponse(
        request=request,
        name="documents.html",
        context={
            "user": user,
            "active_page": "documents",
            "page_section": "knowledge management",
            "csrf_token": csrf_token,
            "documents": documents,
            "document_count": store.count_documents_for_user(
                user_id=user["user_id"],
                is_admin=user["role"] == "admin",
            ),
            "query": query,
            "search_results": search_results,
            "search_error": search_error,
            "message": request.query_params.get("message"),
            "error": request.query_params.get("error"),
        },
    )

    if not request.cookies.get(CSRF_COOKIE_NAME):
        set_csrf_cookie(response, csrf_token)

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# DOCUMENT DETAIL
# --------------------------------------------------

@router.get(
    "/workspace/documents/view/{document_hash}",
    response_class=HTMLResponse,
)
async def document_detail_page(
    request: Request,
    document_hash: str,
):

    user = get_web_user(request)

    if user is None:
        return RedirectResponse(
            url="/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    if not re.fullmatch(
        r"[a-fA-F0-9]{64}",
        document_hash,
    ):
        return HTMLResponse(
            "Invalid document identifier.",
            status_code=400,
        )

    document_data = sqlite_document_store.get_document_for_user(
        document_hash=document_hash,
        user_id=user["user_id"],
        is_admin=user["role"] == "admin",
    )

    if document_data is None:
        return HTMLResponse(
            "Document not found or access denied.",
            status_code=404,
        )

    # Record document view only after successful access authorization.
    sqlite_document_store.record_audit_event(
        document_hash=document_hash,
        actor_user_id=user["user_id"],
        action="document.viewed",
        details={
            "filename": document_data["metadata"]["filename"],
            "source": "browser",
        },
    )

    audit_events = sqlite_document_store.list_audit_events(
        document_hash=document_hash,
        limit=50,
    )

    response = templates.TemplateResponse(
        request=request,
        name="document_detail.html",
        context={
            "user": user,
            "active_page": "documents",
            "page_section": "documents",
            "csrf_token": request.cookies.get(
                CSRF_COOKIE_NAME,
                "",
            ),
            "document": document_data["metadata"],
            "chunks": document_data["chunks"],
            "audit_events": audit_events,
        },
    )

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# BROWSER DOCUMENT DOWNLOAD
# --------------------------------------------------

@router.get(
    "/workspace/documents/view/{document_hash}/download",
)
async def browser_download_document(
    request: Request,
    document_hash: str,
):
    """Download original document using browser session authentication."""

    user = get_web_user(request)

    if user is None:
        return RedirectResponse(
            url="/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    # Validate SHA-256 document identifier.
    if not re.fullmatch(
        r"[a-fA-F0-9]{64}",
        document_hash,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid document identifier.",
        )

    store = document_ingestion_service.store

    # Verify document access.
    result = store.get_document_for_user(
        document_hash=document_hash,
        user_id=user["user_id"],
        is_admin=user["role"] == "admin",
    )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found or access denied.",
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
            document_hash,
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

    # Record successful download.
    store.record_audit_event(
        document_hash=document_hash,
        actor_user_id=user["user_id"],
        action="document.downloaded",
        details={
            "filename": metadata["filename"],
            "file_type": metadata["file_type"],
            "source": "browser",
        },
    )

    response = FileResponse(
        path=file_path,
        filename=metadata["filename"],
        media_type="application/octet-stream",
    )

    response.headers["Cache-Control"] = "private, no-store"

    return response

# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

@router.post("/workspace/documents/upload")
async def browser_upload_document(
    request: Request,
    file: UploadFile = File(...),
    csrf_token: str = Form(...),
    user: dict | None = Depends(require_web_user),
):

    if user is None:
        return RedirectResponse(
            "/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    if not valid_csrf_token(request, csrf_token):
        raise HTTPException(
            status_code=403,
            detail="Invalid CSRF token.",
        )

    try:
        content = await file.read(
            MAX_FILE_SIZE_BYTES + 1
        )

        if len(content) > MAX_FILE_SIZE_BYTES:
            return RedirectResponse(
                "/workspace/documents?error=Document%20exceeds%20the%205%20MB%20limit",
                status_code=status.HTTP_303_SEE_OTHER,
            )

        result = document_ingestion_service.ingest(
            filename=file.filename or "",
            content=content,
            owner_id=user["user_id"],
        )

        document_hash = result["document"]["document_hash"]

        document_ingestion_service.store.record_audit_event(
            document_hash=document_hash,
            actor_user_id=user["user_id"],
            action="document.uploaded",
            details={
                "filename": file.filename or "",
                "file_size_bytes": len(content),
                "source": "browser",
            },
        )

        return RedirectResponse(
            "/workspace/documents?message=Document%20uploaded%20successfully",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    except DocumentLoadError as exc:
        return RedirectResponse(
            "/workspace/documents?error=" + str(exc).replace(" ", "%20"),
            status_code=status.HTTP_303_SEE_OTHER,
        )

    except ValueError as exc:
        return RedirectResponse(
            "/workspace/documents?error=" + str(exc).replace(" ", "%20"),
            status_code=status.HTTP_303_SEE_OTHER,
        )

    finally:
        await file.close()


# --------------------------------------------------
# AI ASSISTANT
# --------------------------------------------------

@router.get(
    "/assistant",
    response_class=HTMLResponse,
)
async def assistant_page(
    request: Request,
    user: dict | None = Depends(require_web_user),
):

    if user is None:
        return RedirectResponse(
            "/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    models = []
    model_error = None

    try:
        models = await ollama_service.list_models()

    except (httpx.HTTPError, ValueError):
        model_error = (
            "Ollama is unavailable. Check that the service is running."
        )

    csrf_token = request.cookies.get(CSRF_COOKIE_NAME)

    if not csrf_token:
        csrf_token = create_csrf_token()

    response = templates.TemplateResponse(
        request=request,
        name="assistant.html",
        context={
            "user": user,
            "active_page": "assistant",
            "page_section": "AI workspace",
            "csrf_token": csrf_token,
            "models": models,
            "default_model": DEFAULT_MODEL,
            "model_error": model_error,
            "answer": None,
            "question": "",
            "selected_model": DEFAULT_MODEL,
            "latency_ms": None,
            "tokens_per_second": None,
            "error": None,
        },
    )

    if not request.cookies.get(CSRF_COOKIE_NAME):
        set_csrf_cookie(response, csrf_token)

    response.headers["Cache-Control"] = "no-store"

    return response


@router.post(
    "/assistant/ask",
    response_class=HTMLResponse,
)
async def browser_ask_question(
    request: Request,
    question: str = Form(...),
    model: str = Form(...),
    max_tokens: int = Form(512),
    csrf_token: str = Form(...),
    user: dict | None = Depends(require_web_user),
):

    if user is None:
        return RedirectResponse(
            "/login",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    if not valid_csrf_token(request, csrf_token):
        raise HTTPException(
            status_code=403,
            detail="Invalid CSRF token.",
        )

    question = question.strip()

    if not 5 <= len(question) <= 8000:
        raise HTTPException(
            status_code=422,
            detail="Question must contain between 5 and 8000 characters.",
        )

    max_tokens = min(
        max(1, max_tokens),
        MAX_GENERATION_TOKENS,
    )

    models = []
    answer = None
    error = None
    latency_ms = None
    tokens_per_second = None

    try:
        models = await ollama_service.list_models()

        installed = {
            item.get("name")
            for item in models
        }

        if model not in installed:
            error = "Selected model is not installed in Ollama."

        else:
            result = await ollama_service.generate(
                question=question,
                model=model,
                max_tokens=max_tokens,
            )

            answer = (
                result.get("response") or ""
            ).strip()

            if not answer:
                error = "Ollama returned an empty response."

            else:
                latency_ms = result.get("latency_ms")
                tokens_per_second = result.get(
                    "tokens_per_second"
                )

    except (httpx.HTTPError, ValueError) as exc:
        error = f"AI request failed: {exc}"

    csrf_token_new = create_csrf_token()

    response = templates.TemplateResponse(
        request=request,
        name="assistant.html",
        context={
            "user": user,
            "active_page": "assistant",
            "page_section": "AI workspace",
            "csrf_token": csrf_token_new,
            "models": models,
            "default_model": DEFAULT_MODEL,
            "model_error": None,
            "answer": answer,
            "question": question,
            "selected_model": model,
            "latency_ms": latency_ms,
            "tokens_per_second": tokens_per_second,
            "error": error,
        },
    )

    set_csrf_cookie(response, csrf_token_new)

    response.headers["Cache-Control"] = "no-store"

    return response
