import json
import os
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from google import genai
from google.genai.errors import APIError
from google.genai import types as genai_types

DEFAULT_LOCAL_MODEL = "qwen2.5:7b"
DEFAULT_MODELS = {
    "local": DEFAULT_LOCAL_MODEL,
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}

SYSTEM_PROMPT = (
    "You are an assistant that generates clear, structured meeting summaries. "
    "Follow the user's instruction precisely, keep it concise, and prefer bullets."
)


class SummaryClient(Protocol):
    def summarize(self, transcript: str, instruction: str) -> str: ...


def _prompts(transcript: str, instruction: str) -> tuple[str, str]:
    user_prompt = (
        f"Instruction:\n{instruction.strip()}\n\n"
        f"Transcript:\n{transcript.strip()}\n\n"
        "Return only the summary."
    )
    return SYSTEM_PROMPT, user_prompt


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json"}
    request_headers.update(headers or {})
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            response_data = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Model API returned HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not connect to model API: {exc.reason}") from exc

    try:
        result = json.loads(response_data)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Model API returned an invalid JSON response.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Model API returned an unexpected response.")
    return result


class OllamaClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_LOCAL_MODEL)
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")

    def summarize(self, transcript: str, instruction: str) -> str:
        if not transcript.strip() or not instruction.strip():
            return ""
        system_prompt, user_prompt = _prompts(transcript, instruction)
        result = _post_json(
            f"{self.base_url}/api/chat",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 8192},
            },
        )
        message = result.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(
                f"Ollama returned no summary. Make sure '{self.model}' is installed "
                f"(run `ollama pull {self.model}`)."
            )
        return text.strip()


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODELS["gemini"])
        self.client: genai.Client | None = None

    def summarize(self, transcript: str, instruction: str) -> str:
        if not transcript.strip() or not instruction.strip():
            return ""
        if self.client is None:
            api_key = self.api_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Enter a Gemini API key or configure GEMINI_API_KEY in .env."
                )
            self.client = genai.Client(api_key=api_key)

        system_prompt, user_prompt = _prompts(transcript, instruction)
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=[
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=user_prompt)],
                    )
                ],
                config=genai_types.GenerateContentConfig(
                    temperature=0.2,
                    top_p=0.9,
                    max_output_tokens=1024,
                    system_instruction=system_prompt,
                ),
            )
        except APIError as exc:
            raise RuntimeError(f"Gemini API request failed: {exc}") from exc
        return (response.text or "").strip()


class OpenAIClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or DEFAULT_MODELS["openai"]

    def summarize(self, transcript: str, instruction: str) -> str:
        if not transcript.strip() or not instruction.strip():
            return ""
        if not self.api_key:
            raise RuntimeError(
                "Enter an OpenAI API key or configure OPENAI_API_KEY in .env."
            )
        system_prompt, user_prompt = _prompts(transcript, instruction)
        result = _post_json(
            "https://api.openai.com/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            },
            {"Authorization": f"Bearer {self.api_key}"},
        )
        choices = result.get("choices")
        message = (
            choices[0].get("message") if isinstance(choices, list) and choices else None
        )
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("OpenAI returned no summary.")
        return text.strip()


class AnthropicClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or DEFAULT_MODELS["anthropic"]

    def summarize(self, transcript: str, instruction: str) -> str:
        if not transcript.strip() or not instruction.strip():
            return ""
        if not self.api_key:
            raise RuntimeError(
                "Enter an Anthropic API key or configure ANTHROPIC_API_KEY in .env."
            )
        system_prompt, user_prompt = _prompts(transcript, instruction)
        result = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": 1024,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        content = result.get("content")
        text = (
            "\n".join(
                block["text"]
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
            if isinstance(content, list)
            else ""
        )
        if not text.strip():
            raise RuntimeError("Anthropic returned no summary.")
        return text.strip()


def create_summary_client(
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
) -> SummaryClient:
    if provider == "local":
        return OllamaClient(model=model)
    if provider == "gemini":
        return GeminiClient(api_key=api_key, model=model)
    if provider == "openai":
        return OpenAIClient(api_key=api_key, model=model)
    if provider == "anthropic":
        return AnthropicClient(api_key=api_key, model=model)
    raise ValueError(f"Unsupported model provider: {provider}")
