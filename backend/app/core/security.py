from __future__ import annotations

from typing import Any, Dict

_SENSITIVE_KEY_SUBSTRINGS = ("key", "token", "secret", "password", "authorization", "api_key")


def _looks_sensitive_key(k: str) -> bool:
    k2 = (k or "").strip().lower()
    return any(s in k2 for s in _SENSITIVE_KEY_SUBSTRINGS)


def _mask_string(s: str, show_last: int = 4) -> str:
    if s is None:
        return ""
    s = str(s)
    if len(s) <= show_last:
        return "*" * len(s)
    return "*" * (len(s) - show_last) + s[-show_last:]


def mask_secrets(obj: Any) -> Any:
    """
    Recursively mask sensitive values by key name.
    """
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _looks_sensitive_key(str(k)):
                out[k] = _mask_string(str(v))
            else:
                out[k] = mask_secrets(v)
        return out
    if isinstance(obj, list):
        return [mask_secrets(x) for x in obj]
    return obj
