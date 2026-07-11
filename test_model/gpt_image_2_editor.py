"""Official OpenAI API adapter for GPT Image 2."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

from openai import OpenAI
from PIL import Image

from openai_api_client import get_openai_api_key
from .base_editor import BaseChartEditor


LOGGER = logging.getLogger(__name__)


class GPTImage2Editor(BaseChartEditor):
    def __init__(self, model_path: str = "gpt-image-2-2026-04-21", device: str = "cpu"):
        super().__init__(model_path, device)
        self.client: OpenAI | None = None

    def load(self) -> None:
        if self.client is None:
            self.client = OpenAI(api_key=get_openai_api_key())
        LOGGER.info("Initialized official OpenAI image-edit client for %s", self.model_path)

    def edit_image(self, source_image_path: str, instruction: str, output_path: str) -> bool:
        if self.client is None:
            self.load()

        destination = self.output_path(output_path)
        try:
            with open(source_image_path, "rb") as source_file:
                response = self.client.images.edit(
                    model=self.model_path,
                    image=source_file,
                    prompt=instruction,
                )

            image_b64 = response.data[0].b64_json if response.data else None
            if not image_b64:
                LOGGER.error("GPT Image 2 returned no image data.")
                return False

            destination.write_bytes(base64.b64decode(image_b64))

            # Preserve the benchmark's original resolution-normalization logic.
            with Image.open(source_image_path) as original, Image.open(destination) as generated:
                if generated.size != original.size:
                    generated.resize(original.size, Image.Resampling.LANCZOS).save(destination)
            return True
        except Exception as error:
            LOGGER.error("GPT Image 2 editing failed: %s", error)
            return False

    def unload(self) -> None:
        self.client = None
