"""A model's parameters as bytes: numpy arrays in an npz file. Never pickle: loading uses
allow_pickle=False, so an artifact can hold numbers and strings, never code."""

from __future__ import annotations

import hashlib
import io

import numpy as np


class ArtifactError(ValueError):
    """The bytes are not a model artifact this code can read."""


def pack(arrays: dict[str, np.ndarray]) -> bytes:
    """Arrays → bytes (compressed npz). Object arrays are refused: they would need pickle."""
    for name, value in arrays.items():
        if np.asarray(value).dtype == object:
            raise ArtifactError(f"{name}: object arrays need pickle; use numbers or strings")
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def unpack(data: bytes) -> dict[str, np.ndarray]:
    """Bytes → arrays, without pickle."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            return {name: npz[name] for name in npz.files}
    except Exception as exc:  # noqa: BLE001 - a broken or pickled artifact
        raise ArtifactError(f"not a readable artifact ({type(exc).__name__})") from exc


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
