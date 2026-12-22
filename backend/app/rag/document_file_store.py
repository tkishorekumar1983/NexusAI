from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from app.ingestion.document_loader import (
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
)


class DocumentFileStore:
    """Secure local storage for original uploaded documents."""

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_filename(filename: str) -> str:
        if not filename or not filename.strip():
            raise ValueError("A filename is required.")

        # Treat both Windows and POSIX separators as path separators.
        safe_name = filename.replace("\\", "/").split("/")[-1].strip()

        if safe_name in {"", ".", ".."}:
            raise ValueError("Invalid document filename.")

        extension = Path(safe_name).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError("Unsupported document file type.")

        return extension

    @staticmethod
    def _validate_hash(document_hash: str) -> str:
        if not re.fullmatch(r"[a-fA-F0-9]{64}", document_hash or ""):
            raise ValueError("Invalid document hash.")

        return document_hash.lower()

    def _path_for(self, document_hash: str, extension: str) -> Path:
        safe_hash = self._validate_hash(document_hash)
        destination = (self.storage_dir / f"{safe_hash}{extension}").resolve()

        if destination.parent != self.storage_dir:
            raise ValueError("Invalid document storage path.")

        return destination

    def save(
        self,
        filename: str,
        content: bytes,
        document_hash: str | None = None,
    ) -> dict:
        extension = self._validate_filename(filename)

        if not isinstance(content, bytes) or not content:
            raise ValueError("Document content must not be empty.")

        if len(content) > MAX_FILE_SIZE_BYTES:
            raise ValueError("Document exceeds the 5 MB upload limit.")

        calculated_hash = hashlib.sha256(content).hexdigest()

        if document_hash and self._validate_hash(document_hash) != calculated_hash:
            raise ValueError("Document hash does not match file content.")

        destination = self._path_for(calculated_hash, extension)

        if destination.exists():
            if destination.read_bytes() != content:
                raise OSError("Existing stored file does not match its hash.")
            return {
                "document_hash": calculated_hash,
                "stored_filename": destination.name,
                "storage_path": str(destination),
                "duplicate": True,
            }

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.storage_dir,
                prefix=".upload-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            # Atomic publication of the completed file.
            try:
                os.link(temporary_path, destination)
                duplicate = False
            except FileExistsError:
                if destination.read_bytes() != content:
                    raise OSError(
                        "Existing stored file does not match its hash."
                    )
                duplicate = True

            return {
                "document_hash": calculated_hash,
                "stored_filename": destination.name,
                "storage_path": str(destination),
                "duplicate": duplicate,
            }

        finally:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink()

    def get_path(
        self,
        document_hash: str,
        file_type: str,
    ) -> Path | None:
        extension = f".{file_type.lower().lstrip('.')}"
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError("Unsupported document file type.")

        path = self._path_for(document_hash, extension)

        if not path.is_file():
            return None

        return path

    def delete(self, document_hash: str, file_type: str) -> bool:
        path = self.get_path(document_hash, file_type)

        if path is None:
            return False

        path.unlink()
        return True


