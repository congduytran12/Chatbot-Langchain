"""One chat model that asks several hosted providers in turn, so the pages never need a model picker.

The providers with a key are asked in this order, and the next one is asked at once when one fails or answers
429 (too many requests: that provider then rests for its Retry-After time, or a minute, and is tried last):

    GROQ_API_KEY        GROQ_MODEL        (openai/gpt-oss-120b)
    OPENROUTER_API_KEY  OPENROUTER_MODEL  (nvidia/nemotron-3-ultra)
    GEMINI_API_KEY      GEMINI_MODEL      (gemini-3.8-flash)
    CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID
                        CLOUDFLARE_MODEL  (@cf/openai/gpt-oss-120b)

Each also has an optional <NAME>_API_URL override. All of them speak the OpenAI chat format. The keys are read from
the environment or from Streamlit's secrets, so they are never typed into the page.
"""
import json
import threading
import time

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ChatMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

RATE_LIMIT_PAUSE = 60  # seconds a provider that answered 429 is left alone when it didn't say how long
MAX_PAUSE = 600  # whatever a provider asks for, it is asked again after this long at the latest
CONNECT_TIMEOUT = 5  # seconds to reach a provider
READ_TIMEOUT = 30  # seconds a provider may stay silent before the next one is asked
MAX_STOP = 4  # the most stop sequences the OpenAI format allows

paused_until = {}  # provider name -> time.monotonic() until which it is tried last
_paused_lock = threading.Lock()


class ProviderError(Exception):
    """A provider could not answer (unreachable, an error status, an invalid or empty answer)."""


class RateLimited(ProviderError):
    """A provider answered 429. retry_after is how long it asked us to wait, in seconds."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


def configured(get):
    """The providers that have a key, in the order they are asked. get(name) returns a setting or None."""
    found = []
    if get("GROQ_API_KEY"):
        found.append({
            "name": "groq", "key": get("GROQ_API_KEY"), "model": get("GROQ_MODEL") or "openai/gpt-oss-120b",
            "url": get("GROQ_API_URL") or "https://api.groq.com/openai/v1/chat/completions",
            "extra": {"reasoning_effort": "low"}})
    if get("OPENROUTER_API_KEY"):
        found.append({
            "name": "openrouter", "key": get("OPENROUTER_API_KEY"),
            "model": get("OPENROUTER_MODEL") or "nvidia/nemotron-3-ultra",
            "url": get("OPENROUTER_API_URL") or "https://openrouter.ai/api/v1/chat/completions",
            "extra": {"reasoning": {"effort": "low"}}})
    if get("GEMINI_API_KEY"):
        found.append({
            "name": "gemini", "key": get("GEMINI_API_KEY"), "model": get("GEMINI_MODEL") or "gemini-3.8-flash",
            "url": get("GEMINI_API_URL")
            or "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "extra": {"reasoning_effort": "low"}})
    if get("CLOUDFLARE_API_TOKEN") and (get("CLOUDFLARE_ACCOUNT_ID") or get("CLOUDFLARE_API_URL")):
        found.append({
            "name": "cloudflare", "key": get("CLOUDFLARE_API_TOKEN"),
            "model": get("CLOUDFLARE_MODEL") or "@cf/openai/gpt-oss-120b",
            "url": get("CLOUDFLARE_API_URL") or "https://api.cloudflare.com/client/v4/accounts/%s/ai/v1/chat/completions"
            % get("CLOUDFLARE_ACCOUNT_ID"),
            "extra": {"reasoning_effort": "low"}})
    return found


def retry_after_seconds(value):
    """The seconds of a Retry-After header (a number; a date or nothing gives the default pause)."""
    try:
        return max(1, min(MAX_PAUSE, int(float(value))))
    except (TypeError, ValueError):
        return RATE_LIMIT_PAUSE


def pause_provider(name, seconds=None):
    with _paused_lock:
        paused_until[name] = time.monotonic() + (seconds or RATE_LIMIT_PAUSE)


def in_order(found):
    """The providers in the order to try them: the ones not paused first (as configured), the paused ones after
    them, so a provider that returned 429 is still the last resort instead of being dropped."""
    now = time.monotonic()
    with _paused_lock:
        ready = [p for p in found if paused_until.get(p["name"], 0) <= now]
    return ready + [p for p in found if p not in ready]


def _text(content):
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content if isinstance(content, str) else str(content)


def _role(message):
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, ChatMessage) and message.role in ("system", "assistant", "user"):
        return message.role
    return "user"  # human messages and anything else


def _open(provider, messages, stop, temperature):
    """The streaming response of one provider; raises RateLimited / ProviderError when it can't be used."""
    body = {"model": provider["model"], "temperature": temperature, "stream": True,
            "messages": [{"role": _role(m), "content": _text(m.content)} for m in messages]}
    if stop:
        body["stop"] = list(stop)[:MAX_STOP]
    body.update(provider.get("extra") or {})
    headers = {"Content-Type": "application/json"}
    if provider.get("key"):
        headers["Authorization"] = "Bearer " + provider["key"]
    response = requests.post(provider["url"], headers=headers, json=body, stream=True,
                             timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if response.status_code == 429:
        response.close()
        raise RateLimited("%s returned status 429" % provider["name"],
                          retry_after_seconds(response.headers.get("Retry-After")))
    if response.status_code != 200:
        response.close()
        raise ProviderError("%s returned status %s" % (provider["name"], response.status_code))
    return response


def _pieces(provider, response):
    """The text pieces of a server-sent-events answer in the OpenAI format."""
    for raw in response.iter_lines():
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("error"):
            raise ProviderError("%s returned an error while answering" % provider["name"])
        try:
            piece = event["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
        if isinstance(piece, str) and piece:
            yield piece


class FailoverChat(BaseChatModel):
    """A chat model that asks `providers` (dicts as `configured` builds them) in turn and streams the first answer.

    A provider that fails before it has said anything is skipped; one that fails half way through an answer raises,
    because the text already shown can't be taken back.
    """

    providers: list
    temperature: float = 0
    answered_by: str = ""  # name of the provider that gave the latest answer

    @property
    def _llm_type(self):
        return "failover-openai-compatible"

    @property
    def _identifying_params(self):
        return {"providers": [(p["name"], p["model"]) for p in self.providers], "temperature": self.temperature}

    def _stream(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        errors = []
        for provider in in_order(self.providers):
            started = False
            try:
                with _open(provider, messages, stop, self.temperature) as response:
                    for piece in _pieces(provider, response):
                        if not started:
                            self.answered_by = provider["name"]
                        started = True
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
                        if run_manager:
                            run_manager.on_llm_new_token(piece, chunk=chunk)
                        yield chunk
                if started:
                    return
                errors.append("%s answered with nothing" % provider["name"])
            except RateLimited as error:  # this provider rests, the next one is asked at once
                pause_provider(provider["name"], error.retry_after)
                if started:
                    raise
                errors.append(str(error))
            except (requests.RequestException, ProviderError, ValueError) as error:
                if started:
                    raise ProviderError("%s stopped answering: %s" % (provider["name"], error)) from error
                errors.append("%s failed: %s" % (provider["name"], error))
        raise ProviderError("No provider answered (%s)" % "; ".join(errors[:4]) if errors
                            else "No provider is configured")

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        text = "".join(_text(chunk.message.content)
                       for chunk in self._stream(messages, stop=stop, run_manager=run_manager, **kwargs))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

