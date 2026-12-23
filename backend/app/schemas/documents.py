from pydantic import BaseModel, Field, EmailStr

class DocumentSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="Search query for ingested documents",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of matching chunks",
    )

class DocumentShareRequest(BaseModel):
    """Request to share a document with an existing user."""

    email: EmailStr
