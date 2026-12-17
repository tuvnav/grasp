import json
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from grasp.configs import ModelConfig


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]
    result: str | None = None
    error: str | None = None
    # wall-clock time in seconds spent executing this function call
    elapsed: float | None = None


class Reasoning(BaseModel):
    id: str
    content: str | None = None
    summary: str | None = None
    encrypted_content: str | None = None


class ResponseMessage(BaseModel):
    id: str
    content: str


def strip_none(s: str | None) -> str | None:
    if s is None:
        return None

    s = s.strip()
    if not s:
        return None

    return s


class UnexpectedApiResponse(ValueError):
    """The endpoint answered with a 2xx status but not with a model response
    (e.g. the html page of a proxy: a dropped VPN, a server that is down)."""


type OutageKind = Literal["rate_limit", "outage"]

# in OpenWebUI's 422 error for its daily budget and its limit per minute, both
# in its former JSON text (type budget_exceeded) and in its plain text since
# December 2026
OPENWEBUI_BUDGET_EXCEEDED_TEXT = "exceeded your daily budget"


def outage_kind(error: Exception) -> OutageKind | None:
    """
    Whether the error of a model call is one that passes with time: a rate
    limit (429; OpenWebUI's 422 with OPENWEBUI_BUDGET_EXCEEDED_TEXT, which is
    also its limit per minute; still there after the waits, it is the daily
    budget, and the caller may switch keys) or an outage (403 or
    5xx of a proxy, an html page instead of a response, no connection); None
    for any other error.
    """
    if isinstance(error, UnexpectedApiResponse):
        return "outage"
    status_code = getattr(error, "status_code", None)
    if status_code == 429 or (status_code == 422 and OPENWEBUI_BUDGET_EXCEEDED_TEXT in str(error)):
        return "rate_limit"
    if status_code == 403 or (status_code is not None and status_code >= 500):
        return "outage"
    # the connection errors of the openai and the anthropic sdk (timeouts included)
    if type(error).__name__ in ("APIConnectionError", "APITimeoutError"):
        return "outage"
    return None


def check_api_response(response: Any, expected: type, endpoint: str | None) -> None:
    # both the openai and the anthropic sdk hand back the raw response body as
    # a plain string if the endpoint answers with a 2xx status but something
    # that is not the expected object, for example an html error page from a
    # proxy in front of a model server that is down; without this check that
    # only surfaces as a confusing AttributeError while converting the response
    if isinstance(response, expected):
        return

    body = str(response)
    if len(body) > 500:
        body = body[:500] + "..."

    # qualify with the sdk package, since both sdks have generic type names
    # like Response and Message that also exist in grasp itself
    name = f"{expected.__module__.split('.')[0]}.{expected.__name__}"
    raise UnexpectedApiResponse(
        f"Expected {name} from {endpoint or 'the default model endpoint'}, "
        f"but got {type(response).__name__}: {body}"
    )


class Response(BaseModel):
    id: str
    message: str | ResponseMessage | None = None
    reasoning: Reasoning | None = None
    tool_calls: list[ToolCall] = []
    usage: dict | None = None
    prompt_token_ids: list[int] | None = None
    token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None
    token_texts: list[str] | None = None
    # wall-clock time in seconds spent generating this response
    elapsed: float | None = None
    raw: Any = Field(default=None, exclude=True)

    @property
    def is_empty(self) -> bool:
        return self.message is None and self.reasoning is None and not self.tool_calls

    @property
    def message_content(self) -> str | None:
        if isinstance(self.message, str):
            return self.message
        elif isinstance(self.message, ResponseMessage):
            return self.message.content
        return None

    @property
    def has_content(self) -> bool:
        # a message object with an empty string is not content
        content = self.message_content
        return bool(content and content.strip()) or self.has_reasoning_content

    @property
    def has_reasoning_content(self) -> bool:
        return self.reasoning_content is not None

    @property
    def reasoning_content(self) -> str | None:
        if self.reasoning is None:
            return None
        return self.reasoning.content or self.reasoning.summary

    def get_content(self) -> dict[str, str]:
        content = {}

        if self.has_reasoning_content:
            reasoning: str = self.reasoning.content or self.reasoning.summary  # type: ignore
            content["reasoning"] = reasoning

        if isinstance(self.message, str):
            content["content"] = self.message
        elif isinstance(self.message, ResponseMessage):
            content["content"] = self.message.content

        return content

    def hash(self) -> str:
        msg: dict[str, Any] = {
            "msg": self.message.content
            if isinstance(self.message, ResponseMessage)
            else self.message,
            "reasoning": self.reasoning.model_dump(exclude={"id"})
            if self.reasoning
            else None,
            "tool_calls": sorted(
                (tc.name, json.dumps(tc.args, sort_keys=True)) for tc in self.tool_calls
            ),
        }
        return json.dumps(msg, sort_keys=True)


class Message(BaseModel):
    name: str | None = Field(default=None, exclude=True)
    role: str
    content: str | Response

    @staticmethod
    def system(content: str, name: str | None = None) -> "Message":
        return Message(name=name, role="system", content=content)

    @staticmethod
    def user(content: str, name: str | None = None) -> "Message":
        return Message(name=name, role="user", content=content)

    @staticmethod
    def assistant(content: Response, name: str | None = None) -> "Message":
        return Message(name=name, role="assistant", content=content)


class Model:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def __call__(self, *args, **kwargs) -> Response:
        start = time.monotonic()
        response = self.call_through_outages(*args, **kwargs)
        response.elapsed = time.monotonic() - start
        return response

    def call_through_outages(self, *args, **kwargs) -> Response:
        """
        call, made again after the waits of the config while it fails with a
        rate limit (rate_limit_wait_seconds) or an outage
        (outage_wait_seconds); then the error is raised. Beyond the retries
        of the sdk, which wait only seconds.
        """
        waits = {
            "rate_limit": iter(self.config.rate_limit_wait_seconds),
            "outage": iter(self.config.outage_wait_seconds),
            }
        while True:
            try:
                return self.call(*args, **kwargs)
            except Exception as error:
                kind = outage_kind(error)
                wait_seconds = next(waits[kind], None) if kind is not None else None
                if wait_seconds is None:
                    raise
                logging.getLogger("GRASP").warning(
                    f"model call failed ({kind}), again in {wait_seconds:.0f}s: {str(error)[:200]}"
                    )
                time.sleep(wait_seconds)

    def call(
        self,
        messages: list[Message],
        fns: list[dict],
        config: ModelConfig | None = None,
    ) -> Response:
        raise NotImplementedError
