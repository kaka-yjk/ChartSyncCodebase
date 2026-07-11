"""Shared interface for the public ChartSync image-editing adapters."""

from __future__ import annotations

from pathlib import Path


class BaseChartEditor:
    """Minimal common interface for API-backed image editors."""

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device

    def load(self) -> None:
        """Initialize an API client when an implementation needs one."""

    def edit_image(self, source_image_path: str, instruction: str, output_path: str) -> bool:
        raise NotImplementedError

    def unload(self) -> None:
        """Release resources held by an implementation, if any."""

    @staticmethod
    def output_path(value: str) -> Path:
        path = Path(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
