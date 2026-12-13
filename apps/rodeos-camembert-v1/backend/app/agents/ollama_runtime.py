
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import AgentRuntimeConfig, RuntimeType


class OllamaRuntimeError(Exception):
    """Base exception for Ollama runtime errors."""


class OllamaConnectionError(OllamaRuntimeError):
    """Ollama is unavailable or cannot be reached."""


class OllamaRequestError(OllamaRuntimeError):
    """Ollama rejected a request or returned an invalid response."""


class OllamaRuntime:
    """Local Ollama runtime for model discovery and inference."""

    def __init__(self, config: AgentRuntimeConfig):
        if config.runtime_type != RuntimeType.LOCAL_OLLAMA:
            raise ValueError(
                "OllamaRuntime only supports LOCAL_OLLAMA configurations."
            )

        if config.model is None:
            raise ValueError(
                "A model configuration is required for OllamaRuntime."
            )

        self.config = config
        self.base_url = (
            config.base_url or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.model = config.model

    def _request(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:

        url = f"{self.base_url}{endpoint}"

        headers = {"Accept": "application/json"}
        data = None

        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")

        request = Request(
            url=url,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )

        effective_timeout = (
            timeout
            if timeout is not None
            else self.config.connection_timeout_seconds
        )

        try:
            with urlopen(
                request,
                timeout=effective_timeout,
            ) as response:
                raw = response.read().decode("utf-8")

        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OllamaRequestError(
                f"Ollama returned HTTP {exc.code}: {detail}"
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise OllamaConnectionError(
                f"Ollama request failed at {url}: {exc}"
            ) from exc

        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaRequestError(
                "Ollama returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise OllamaRequestError(
                "Ollama returned an unexpected response format."
            )

        return result

    def check_connection(self) -> dict[str, Any]:
        """Check Ollama availability."""

        result = self._request(
            "/api/version",
            timeout=self.config.connection_timeout_seconds,
        )

        return {
            "available": True,
            "base_url": self.base_url,
            "version": result.get("version"),
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Return installed Ollama models."""

        result = self._request(
            "/api/tags",
            timeout=self.config.connection_timeout_seconds,
        )

        models = result.get("models", [])

        if not isinstance(models, list):
            raise OllamaRequestError(
                "Unexpected model list returned by Ollama."
            )

        return models

    def get_model(
        self,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Find an installed model by exact name."""

        requested_name = model_name or self.model.model_name

        for model in self.list_models():
            if model.get("name") == requested_name:
                return model

        raise OllamaRequestError(
            f"Model '{requested_name}' is not installed in Ollama."
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        model_name: str | None = None,
        temperature: float | None = None,
        think: bool | str | None = None,
    ) -> dict[str, Any]:
        """Execute a non-streaming Ollama chat completion."""

        if not messages:
            raise ValueError("At least one message is required.")

        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(
                    "Each message must be a dictionary."
                )

            if message.get("role") not in {
                "system",
                "user",
                "assistant",
                "tool",
            }:
                raise ValueError(
                    f"Unsupported message role: {message.get('role')}"
                )

            if not isinstance(message.get("content"), str):
                raise ValueError(
                    "Message content must be a string."
                )

        selected_model = model_name or self.model.model_name

        selected_temperature = (
            temperature
            if temperature is not None
            else self.model.temperature
        )

        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": selected_temperature,
            },
        }

        if think is not None:
            payload["think"] = think

        result = self._request(
            "/api/chat",
            payload,
            timeout=self.config.inference_timeout_seconds,
        )

        message = result.get("message")

        if not isinstance(message, dict):
            raise OllamaRequestError(
                "Ollama response does not contain a valid message."
            )

        return {
            "model": result.get("model", selected_model),
            "message": message,
            "done": result.get("done", False),
            "total_duration": result.get("total_duration"),
            "load_duration": result.get("load_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count"),
        }
