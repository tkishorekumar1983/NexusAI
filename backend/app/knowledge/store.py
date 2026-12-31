"""Configured knowledge-base storage backend."""
from app.core.config import DATABASE_BACKEND
from app.knowledge.sqlite_knowledge_base_store import sqlite_knowledge_base_store

if DATABASE_BACKEND == "postgres":
    from app.knowledge.postgres_knowledge_base_store import PostgresKnowledgeBaseStore
    knowledge_base_store = PostgresKnowledgeBaseStore()
else:
    knowledge_base_store = sqlite_knowledge_base_store
