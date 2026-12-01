"""Shared training horizon configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HorizonConfig:
    name: str
    model_name: str


HORIZONS = {
    "short": HorizonConfig("short", "short_window"),
    "long": HorizonConfig("long", "long_window_24h"),
}
