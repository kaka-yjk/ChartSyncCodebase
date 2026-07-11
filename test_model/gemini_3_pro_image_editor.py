"""Official Gemini API adapter for Gemini 3 Pro Image."""

from __future__ import annotations

import logging

from google import genai
from google.genai import types
from PIL import Image

from gemini_api_client import get_gemini_api_key
from .base_editor import BaseChartEditor


LOGGER = logging.getLogger(__name__)


class Gemini3ProImageEditor(BaseChartEditor):
    def __init__(self, model_path: str = "gemini-3-pro-image", device: str = "cpu"):
        super().__init__(model_path, device)
        self.client: genai.Client | None = None

    def load(self) -> None:
        if self.client is None:
            self.client = genai.Client(api_key=get_gemini_api_key())
        LOGGER.info("Initialized official Gemini image-edit client for %s", self.model_path)

    def edit_image(self, source_image_path: str, instruction: str, output_path: str) -> bool:
        if self.client is None:
            self.load()

        destination = self.output_path(output_path)
        try:
            image_bytes = self._read_image(source_image_path)
            response = self.client.models.generate_content(
                model=self.model_path,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=self._mime_type(source_image_path)),
                    instruction,
                ],
                config=types.GenerateContentConfig(
                    temperature=1,
                    max_output_tokens=32768,
                    response_modalities=["TEXT", "IMAGE"],
                    top_p=0.95,
                    safety_settings=[
                        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
                        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
                        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
                        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
                    ],
                ),
            )
            image_data = self._response_image_bytes(response)
            if image_data is None:
                LOGGER.error("Gemini returned no image data.")
                return False

            destination.write_bytes(image_data)

            # Preserve the benchmark's original resolution-normalization logic.
            with Image.open(source_image_path) as original, Image.open(destination) as generated:
                if generated.size != original.size:
                    generated.resize(original.size, Image.Resampling.LANCZOS).save(destination)
            return True
        except Exception as error:
            LOGGER.error("Gemini image editing failed: %s", error)
            return False

    @staticmethod
    def _read_image(path: str) -> bytes:
        with open(path, "rb") as image_file:
            return image_file.read()

    @staticmethod
    def _mime_type(path: str) -> str:
        suffix = path.lower().rsplit(".", 1)[-1]
        return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(
            suffix, "image/png"
        )

    @staticmethod
    def _response_image_bytes(response: object) -> bytes | None:
        for candidate in getattr(response, "candidates", None) or []:
            for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    return inline_data.data
        return None

    def unload(self) -> None:
        self.client = None
