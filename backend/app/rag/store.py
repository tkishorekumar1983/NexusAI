"""Configured document storage backend."""

from app.core.config import DATABASE_BACKEND

if DATABASE_BACKEND.lower() == "postgres":
    from app.rag.postgres_document_store import PostgresDocumentStore

    document_store = PostgresDocumentStore()
else:
    from app.rag.sqlite_document_store import sqlite_document_store

    document_store = sqlite_document_store
