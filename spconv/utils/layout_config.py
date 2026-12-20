# spconv/pytorch/layout_config.py

import os
from enum import Enum


class LayoutMode(str, Enum):
    LEGACY_V1 = "legacy_v1"
    SPCONV_2X = "spconv_2x"


_ENV_NAME = "SPCONV_LAYOUT_MODE"


def _read_layout_mode() -> LayoutMode:
    raw = os.getenv(
        _ENV_NAME,
        LayoutMode.LEGACY_V1.value,
    ).strip().lower()

    aliases = {
        "legacy": LayoutMode.LEGACY_V1,
        "legacy_v1": LayoutMode.LEGACY_V1,
        "spconv": LayoutMode.SPCONV_2X,
        "spconv_2x": LayoutMode.SPCONV_2X,
    }

    if raw not in aliases:
        valid = ", ".join(x.value for x in LayoutMode)
        raise RuntimeError(
            f"Invalid {_ENV_NAME}={raw!r}, "
            f"expected one of: {valid}"
        )

    return aliases[raw]


_LAYOUT_MODE = _read_layout_mode()


def get_layout_mode() -> LayoutMode:
    return _LAYOUT_MODE

_LAYOUT_LOCKED = False


def set_layout_mode(mode):
    global _LAYOUT_MODE

    if _LAYOUT_LOCKED:
        raise RuntimeError(
            "Layout mode is already locked because sparse tensors "
            "or convolution modules have been created. "
            "Restart the process to change SPCONV_LAYOUT_MODE."
        )

    _LAYOUT_MODE = LayoutMode(mode)


def lock_layout_mode():
    global _LAYOUT_LOCKED
    _LAYOUT_LOCKED = True