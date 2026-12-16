"""Bounded HTTP retries and content-addressed caching for public experimental inputs."""

import time
from pathlib import Path

import httpx

from .io_utils import fingerprint, read_json, utc, write_json


class RemoteError(Exception):
    def __init__(self, message, meta=None):
        super().__init__(message)
        self.meta = meta or {}


def request(client, method, url, params=None, body=None, retries=2, interval=0):
    start = time.perf_counter()
    meta = {"at": utc(), "attempts": 0}
    for attempt in range(retries + 1):
        meta["attempts"] += 1
        try:
            res = client.request(method, url, params=params, json=body)
            status = res.status_code
            meta["http_status"] = status
            if status == 200:
                try:
                    value = res.json()
                    if not isinstance(value, dict) or "error" in value:
                        raise ValueError
                except ValueError:
                    raise RemoteError("Invalid API response", meta) from None
                return value, meta
            message = f"HTTP {status}"
            if status not in (408, 429, 500, 502, 503, 504):
                break
            hint = res.headers.get("retry-after", "")
            pause = max(2**attempt, int(hint) if hint.isdigit() else 0)
            if pause > 60:
                break
        except httpx.TransportError as e:
            message = type(e).__name__
            pause = 2**attempt
        finally:
            meta["remote_ms"] = 1000 * (time.perf_counter() - start)
        if attempt < retries:
            time.sleep(max(interval, pause))
    raise RemoteError(message, meta)


def cached(identity, invoke, cache=Path(".cache/responses")):
    """Preserve original timing and spend separately from actual replay cost."""
    key = fingerprint(identity)
    path = cache / (key + ".json")
    if path.exists():
        answer, meta = read_json(path)
        return answer, {
            **meta,
            "cached": True,
            "attempts": 0,
            "estimated_usd": 0.0,
            "original": meta,
        }
    answer, meta = invoke()
    meta.update(request_hash=key, cached=False)
    write_json(path, [answer, meta])
    return answer, meta
