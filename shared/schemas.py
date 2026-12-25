"""Request body schemas and the shared ``APIError`` / JSON error payload helpers.

Used by ``gateway/`` and ``control/`` so every endpoint validates OpenAI-style bodies
and returns the exact same ``{"error": {"message", "type", "param", "code"}}`` shape.
Unknown request fields are allowed on chat requests so newer OpenAI clients keep working.
"""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class StreamOptions(BaseModel):
    """Streaming settings. ``include_usage`` asks for a final chunk with token counts."""

    include_usage: bool = False


class ChatMessage(BaseModel):
    """One message in a conversation.

    ``content`` is None when an assistant message contains only tool calls.
    ``tool_call_id`` links a ``tool`` message to the call it answers. Unknown fields are
    accepted, so newer OpenAI clients keep working.
    """

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class PromptReference(BaseModel):
    """A saved prompt to use, with its variables. Without a version, the live one is used."""

    name: str
    variables: dict[str, str | int | float | bool] = Field(default_factory=dict)
    version: int | None = Field(default=None, ge=1, le=2_147_483_647)


class ChatCompletionRequest(BaseModel):
    """Body of POST /v1/chat/completions, in OpenAI's format.

    Only ``messages`` is required, and only if there is no ``prompt``. Unknown fields are
    accepted here, and each provider adapter then sends only the fields it supports.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    prompt: PromptReference | None = None
    messages: list[ChatMessage] = Field(default_factory=list, validate_default=True)
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: str | list[str] | None = None

    @field_validator("messages")
    @classmethod
    def _need_messages_or_prompt(
        cls, value: list[ChatMessage], info: ValidationInfo
    ) -> list[ChatMessage]:
        """Require at least one message unless a saved prompt supplies the text."""
        if not value and info.data.get("prompt") is None:
            raise ValueError("At least one message is required.")
        return value


class EvalTeamRequest(BaseModel):
    """Optional settings for a test team: requests per minute, rupee budget, blocked topics."""

    rpm: int = Field(default=60, ge=1)
    budget_inr: float = Field(default=20.0, ge=0.0)
    blocked_topics: list[str] = Field(default_factory=list)


class APIError(Exception):
    """An error to show the client. Raise it anywhere while handling a request.

    The handlers in shared/errors.py turn it into the standard JSON format.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        error_type: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Describe the error.

        Args:
            status_code: HTTP status to return.
            code: Stable machine-readable code, such as ``invalid_api_key``.
            message: Explanation for people. Must not contain secrets.
            error_type: Broad category. Chosen from the status code if omitted.
            param: The request field that caused the error, if there is one.
            headers: Extra response headers, such as Retry-After.
        """
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type or default_error_type(status_code)
        self.param = param
        self.headers = headers


def default_error_type(status_code: int) -> str:
    """Return the OpenAI error category that matches an HTTP status."""
    if status_code == 401:
        return "authentication_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def error_payload(
    *,
    message: str,
    code: str,
    error_type: str,
    param: str | None = None,
) -> dict[str, Any]:
    """Build the standard error body as a dictionary. Streams use it directly."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    error_type: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a complete HTTP response containing the standard error body."""
    return JSONResponse(
        status_code=status_code,
        content=error_payload(
            message=message,
            code=code,
            error_type=error_type or default_error_type(status_code),
            param=param,
        ),
        headers=headers,
    )
