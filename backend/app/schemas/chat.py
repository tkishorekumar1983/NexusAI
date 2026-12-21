from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=8000,
        description="Question to send to the LLM"
    )

    model: str | None = Field(
        default=None,
        description="Installed Ollama model name"
    )

    max_tokens: int = Field(
        default=512,
        ge=1,
        le=1024
    )

class AskResponse(BaseModel):
    model: str
    question: str
    response: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None
