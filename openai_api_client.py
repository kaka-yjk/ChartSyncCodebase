"""Minimal asynchronous client for the official OpenAI API.

The dataset construction, OCR, and OpenAI-based judge scripts share this
small wrapper.  It intentionally contains no gateway configuration or
credentials: provide ``OPENAI_API_KEY`` in the environment, or enter it once
at the interactive prompt when the first request is made.
"""

from __future__ import annotations

import asyncio
import base64
import getpass
import os
from pathlib import Path
from typing import Any, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError


_CACHED_API_KEY: Optional[str] = None


def get_openai_api_key() -> str:
    """Return an API key from the environment or a one-time hidden prompt."""
    global _CACHED_API_KEY
    if _CACHED_API_KEY:
        return _CACHED_API_KEY

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        try:
            key = getpass.getpass("Enter OPENAI_API_KEY: ").strip()
        except (EOFError, KeyboardInterrupt) as error:
            raise RuntimeError(
                "OPENAI_API_KEY is required. Set it in the environment before "
                "running non-interactively."
            ) from error
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required to call the OpenAI API.")

    _CACHED_API_KEY = key
    return key


class FlushOpenAI:
    """Compatibility wrapper around the official asynchronous OpenAI SDK.

    Existing pipeline call sites use ``get_client`` followed by ``ainvoke``;
    retaining that narrow interface leaves the construction prompts and their
    sampling parameters unchanged.
    """

    def __init__(self, model: str = "gpt-5.4", timeout: float = 160, temperature: float = 1):
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.client: Optional[AsyncOpenAI] = None

    @staticmethod
    def encode_image(image_path: str | Path) -> str:
        """Encode an image without changing its bytes or MIME payload."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    async def get_client(self) -> AsyncOpenAI:
        if self.client is None:
            self.client = AsyncOpenAI(api_key=get_openai_api_key(), timeout=self.timeout)
        return self.client

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def _create_completion(self, messages: list[dict[str, Any]], response_format: Any = None):
        client = await self.get_client()
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if response_format is not None:
            request["response_format"] = response_format

        try:
            return await client.chat.completions.create(**request)
        except Exception:
            # Some reasoning models only accept their default temperature.
            # Preserve the original pipeline's one-time fallback to 1.
            if self.temperature == 1:
                raise
            request["temperature"] = 1
            return await client.chat.completions.create(**request)

    async def ainvoke(
        self,
        messages: list[dict[str, Any]],
        logger: Any = None,
        output_format: type[BaseModel] | None = None,
        error_time: int = 0,
    ) -> Any:
        if error_time > 3:
            raise ValueError("Model output format invalid: exceeded max retries")

        response_format = None
        if output_format is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "AgentOutput",
                    "description": "Structured output for agent response.",
                    "strict": False,
                    "schema": output_format.model_json_schema(),
                },
            }

        completion = await self._create_completion(messages, response_format=response_format)
        content = completion.choices[0].message.content or ""

        if output_format is None:
            return content

        try:
            return output_format.model_validate_json(content)
        except ValidationError:
            if logger is not None:
                logger.info("LLM output format invalid; requesting regeneration")
            retry_messages = list(messages)
            retry_messages.append({"role": "assistant", "content": content})
            retry_messages.append(
                {
                    "role": "user",
                    "content": "The output format is invalid. Regenerate and ensure required fields match schema.",
                }
            )
            return await self.ainvoke(
                retry_messages,
                logger=logger,
                output_format=output_format,
                error_time=error_time + 1,
            )


__all__ = ["FlushOpenAI", "get_openai_api_key"]
