"""Discover models from a running Ollama instance."""

from __future__ import annotations

from typing import Any, Callable


def fetch_ollama_model_show(
    base_url: str,
    model_name: str,
    *,
    http_post: Callable[..., Any],
    timeout: float = 60,
) -> dict[str, Any]:
    """Return the JSON body from ``POST /api/show`` (model details / Modelfile / parameters)."""
    base = (base_url or "").strip().rstrip("/")
    name = (model_name or "").strip()
    if not name:
        raise ValueError("model name is empty")
    r = http_post(
        f"{base}/api/show",
        json={"name": name},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, dict) else {}


def fetch_ollama_local_model_names(
    base_url: str,
    *,
    http_get: Callable[..., Any],
    timeout: float = 60,
) -> list[str]:
    """Return sorted unique model names from GET /api/tags."""
    base = (base_url or "").strip().rstrip("/")
    r = http_get(f"{base}/api/tags", timeout=timeout)
    r.raise_for_status()
    data = r.json() or {}
    names = []
    for m in data.get("models") or []:
        n = (m.get("name") or "").strip()
        if n:
            names.append(n)
    return sorted(set(names))


def ollama_context_info_from_show(show: dict[str, Any]) -> tuple[int, int]:
    """Return ``(model_max_context, modelfile_num_ctx)`` from an ``/api/show`` body; 0 = unknown.

    ``model_max_context`` is what the model architecture supports (``<arch>.context_length``).
    ``modelfile_num_ctx`` is a ``num_ctx`` parameter baked into the Modelfile, if any.
    """
    model_max = 0
    info = show.get("model_info")
    if isinstance(info, dict):
        for key, val in info.items():
            if str(key).endswith(".context_length"):
                try:
                    model_max = max(model_max, int(val))
                except (TypeError, ValueError):
                    pass
    modelfile = 0
    params = show.get("parameters")
    if isinstance(params, str):
        for line in params.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "num_ctx":
                try:
                    modelfile = int(float(parts[1]))
                except ValueError:
                    pass
    return model_max, modelfile
