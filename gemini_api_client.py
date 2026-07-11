"""Gemini VLM helper backed by Google's official Gen AI SDK."""

from __future__ import annotations

import base64
import getpass
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from google import genai
from google.genai import types


LOGGER = logging.getLogger("gemini_api_client")
_CACHED_API_KEY: Optional[str] = None


def get_gemini_api_key() -> str:
    """Read ``GEMINI_API_KEY`` or request it once from an interactive user."""
    global _CACHED_API_KEY
    if _CACHED_API_KEY:
        return _CACHED_API_KEY

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            key = getpass.getpass("Enter GEMINI_API_KEY: ").strip()
        except (EOFError, KeyboardInterrupt) as error:
            raise RuntimeError(
                "GEMINI_API_KEY is required. Set it in the environment before "
                "running non-interactively."
            ) from error
    if not key:
        raise RuntimeError("GEMINI_API_KEY is required to call the Gemini API.")

    _CACHED_API_KEY = key
    return key


class GeminiVLMClient:
    """Text-and-image client used for Gemini-based ChartSync judging."""

    def __init__(self, model: str = "gemini-3.1-pro-preview", temperature: float = 0.1):
        self.model = model
        self.temperature = temperature
        self.client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if self.client is None:
            self.client = genai.Client(api_key=get_gemini_api_key())
        return self.client

    @staticmethod
    def _decode_image(value: str) -> bytes:
        if value.startswith("data:image"):
            value = value.split(",", 1)[1]
        return base64.b64decode(value)

    @staticmethod
    def _response_text(response: Any) -> str:
        texts: list[str] = []
        for candidate in getattr(response, "candidates", None) or []:
            for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
                text = getattr(part, "text", None)
                if text:
                    texts.append(text)
        if texts:
            return "\n".join(texts)
        return getattr(response, "text", "") or ""

    @staticmethod
    def _image_parts(images: Iterable[bytes]) -> list[types.Part]:
        return [types.Part.from_bytes(data=image, mime_type="image/png") for image in images]

    def extract_json(self, text: str) -> Optional[dict[str, Any]]:
        if not isinstance(text, str):
            text = str(text)
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            return json.loads(match.group(0) if match else text)
        except Exception as error:
            LOGGER.error("JSON extract failed: %s. Raw: %s", error, text[:200])
            return None

    def call_vlm_multi_images_raw(
        self,
        base64_imgs: list[str],
        prompt: str,
        temperature: float,
        model: Optional[str] = None,
    ) -> str:
        labels = ["Source Image", "GroundTruth Image", "ModelOutput Image"]
        contents: list[Any] = []
        for index, image in enumerate(base64_imgs):
            if index < len(labels):
                contents.append(f"{labels[index]}:")
            contents.extend(self._image_parts([self._decode_image(image)]))
        contents.append(prompt)

        try:
            response = self._get_client().models.generate_content(
                model=model or self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=4096,
                    top_p=0.95,
                ),
            )
            return self._response_text(response)
        except Exception as error:
            LOGGER.error("Gemini API call failed: %s", error)
            return ""

    def chat_multimodal(
        self,
        text_prompt: str,
        image_paths: list[Path],
        temperature: float = 0.0,
    ) -> str:
        image_bytes = [path.read_bytes() for path in image_paths]
        contents: list[Any] = [*self._image_parts(image_bytes), text_prompt]
        try:
            response = self._get_client().models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=4096,
                ),
            )
            return self._response_text(response)
        except Exception as error:
            LOGGER.error("Gemini API call failed: %s", error)
            return ""


__all__ = ["GeminiVLMClient", "get_gemini_api_key"]
