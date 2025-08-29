"""
VisionAPI stub (Milestone 3).

Provides a minimal interface so higher-level agents can request food
detection from user-supplied images without relying on an actual ML
model. Later milestones will replace the placeholder implementation
with a YOLOv8 or multimodal-LLM backend.

Design goals
------------
* Deterministic output for tests and offline dev environments.
* Small dependency footprint (standard library only).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence


class VisionAPI:
    """
    Lightweight wrapper that pretends to detect food items in images.

    Parameters
    ----------
    fake_db:
        Optional mapping of image file names ⇒ food list.  If provided,
        :meth:`detect_food` will return the mapped value for exact file
        names; otherwise it falls back to a hard-coded default.
    """

    def __init__(self, fake_db: dict[str, Sequence[str]] | None = None) -> None:
        self._fake_db = {k: list(v) for k, v in (fake_db or {}).items()}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def detect_food(self, image: bytes | str | Path) -> List[str]:
        """
        Return a list of detected food names.

        The placeholder logic does *not* perform real vision inference:
        • If *image* is a ``str``/``Path`` and its stem is present in the
          ``fake_db`` mapping, that value is returned.
        • Otherwise a trivial default is returned so downstream code can
          proceed.
        """
        if isinstance(image, (str, Path)):
            key = Path(image).stem
            if key in self._fake_db:
                return list(self._fake_db[key])

        # Fallback deterministic result
        return ["apple", "banana"]


__all__: list[str] = ["VisionAPI"]