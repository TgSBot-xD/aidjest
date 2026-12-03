"""Device selection shared by training and generation."""

from __future__ import annotations

import torch


def _directml_device() -> torch.device:
    try:
        import torch_directml
    except ImportError as exc:
        raise RuntimeError(
            "DirectML was requested, but torch-directml is not installed. "
            "On Windows run: python -m pip install -r requirements.txt"
        ) from exc

    try:
        return torch_directml.device()
    except Exception as exc:
        raise RuntimeError(
            "torch-directml is installed, but no usable DirectML device was found"
        ) from exc


def resolve_device(requested: str) -> tuple[torch.device, str]:
    """Return a torch device and a stable backend name.

    Supported names are ``directml``/``dml``, ``cuda``, ``cpu`` and ``auto``.
    ``auto`` prefers DirectML, then CUDA, then CPU.
    """
    normalized = requested.strip().lower()
    if normalized in {"directml", "dml"}:
        return _directml_device(), "directml"

    if normalized == "auto":
        try:
            return _directml_device(), "directml"
        except RuntimeError:
            if torch.cuda.is_available():
                return torch.device("cuda"), "cuda"
            return torch.device("cpu"), "cpu"

    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
        return device, "cuda"
    if device.type == "cpu":
        return device, "cpu"
    raise ValueError(
        "device must be one of: directml, dml, cuda, cpu, auto"
    )
