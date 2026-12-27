from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=2000)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ChatTool(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["function"]
    function: FunctionDefinition


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    arguments: str = Field(default="{}")


class ChatToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=256)
    type: Literal["function"]
    function: ToolCallFunction
    extra_content: dict[str, Any] | None = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=100000)
    name: str | None = Field(default=None, max_length=128)
    tool_call_id: str | None = Field(default=None, max_length=256)
    tool_calls: list[ChatToolCall] | None = Field(
        default=None,
        max_length=32,
    )

    @model_validator(mode="after")
    def validate_message(self):
        if self.role == "tool":
            if not self.tool_call_id:
                raise ValueError("Tool messages require tool_call_id.")
            if self.content is None:
                raise ValueError("Tool messages require content.")
            if self.tool_calls:
                raise ValueError("Tool messages cannot contain tool_calls.")

        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id is only valid for tool messages.")

        if self.role != "assistant" and self.tool_calls:
            raise ValueError("Only assistant messages can contain tool_calls.")

        if self.role == "assistant" and self.content is None and not self.tool_calls:
            raise ValueError(
                "Assistant messages require content or tool_calls."
            )

        if self.role in {"system", "user"} and self.content is None:
            raise ValueError("User and system messages require content.")

        return self


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=200)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)

    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    max_tokens: int | None = Field(
        default=1024,
        ge=1,
        le=8192,
    )

    stream: bool = False

    tools: list[ChatTool] | None = Field(
        default=None,
        max_length=32,
    )

    tool_choice: Literal["none", "auto", "required"] | dict[str, Any] | None = None

    parallel_tool_calls: bool | None = None


class ProviderInfo(BaseModel):
    name: str
    configured: bool
    default_model: str
