"""Only sanitized usage and timings leave this transport. No response-body error logs."""

import json
import math
import time

import httpx

from .io_utils import utc
from .remote import RemoteError


def price(model, usage, rates):
    if rates is None or any(
        type(usage.get(k)) is not int for k in ("prompt_tokens", "completion_tokens")
    ):
        return None
    return (
        usage["prompt_tokens"] * rates[0] + usage["completion_tokens"] * rates[1]
    ) / 1_000_000


def usage_record(data):
    if not isinstance(data, dict):
        return {}
    return {
        k: v
        for k, v in data.items()
        if k
        in {
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
            "seconds",
            "duration",
        }
        and isinstance(v, (int, float))
        and math.isfinite(v)
        and v >= 0
    }


def accounting(res, raw, model, rates):
    usage = usage_record(raw.get("usage"))
    for k in (
        "prompt_tokens_details",
        "completion_tokens_details",
        "input_token_details",
    ):
        detail = (
            (raw.get("usage") or {}).get(k)
            if isinstance(raw.get("usage"), dict)
            else None
        )
        if isinstance(detail, dict):
            usage[k] = {
                a: b
                for a, b in detail.items()
                if a
                in ("audio_tokens", "text_tokens", "cached_tokens", "reasoning_tokens")
                and type(b) is int
            }
    cost = None
    try:
        header = float(res.headers.get("x-litellm-response-cost", ""))
        if 0 < header < 1000:
            cost = header
    except ValueError:
        pass
    source = "gateway_header" if cost is not None else None
    # Dashboard token columns alone don't establish an audio-specific billing rule.
    if cost is None and model not in ("gemini-3.5-transcribe", "gpt-audio-1.5"):
        tokens = {
            "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
            "completion_tokens": usage.get(
                "completion_tokens", usage.get("output_tokens")
            ),
        }
        cost = price(model, tokens, rates)
        if cost is not None:
            source = "catalog_token_estimate"
    return usage, cost, source


def exchange(gateway, route, model, amount, *, body=None, audio=None, params=None):
    if not gateway.key:
        raise RemoteError("Missing UMN_API_KEY")
    start = time.perf_counter()
    meta = dict(
        at=utc(),
        attempts=0,
        requested=model,
        endpoint=route,
        history=[],
        estimated_usd=None,
    )
    for i in range(gateway.retries + 1):
        try:
            slot = gateway.limits.reserve(model, route, amount)
        except RemoteError as exc:
            meta["limit"] = True
            raise RemoteError(str(exc), meta) from None
        meta["attempts"] += 1
        mark = time.perf_counter()
        status = None
        cost = None
        pause = 2**i
        try:
            if audio is not None:
                res = gateway.client.post(
                    gateway.base + route,
                    data=params,
                    files={"file": ("clip.wav", audio, "audio/wav")},
                )
            elif body is not None:
                res = gateway.client.post(gateway.base + route, json=body)
            else:
                res = gateway.client.get(gateway.base + route)
            status = res.status_code
            meta["http_status"] = status
            if status == 200:
                try:
                    raw = res.json()
                    if route == "/search_tools/list" and isinstance(raw, list):
                        raw = {"search_tools": raw}
                    if not isinstance(raw, dict) or "error" in raw:
                        raise ValueError
                except ValueError:
                    raise RemoteError("Invalid JSON response", meta) from None
                usage, cost, source = accounting(
                    res, raw, model, gateway.rates_for(model)
                )
                if amount == 0:
                    cost, source = 0, "discovery"
                if route == "/search" and cost is None:
                    cost, source = amount, "configured_search"
                returned = raw.get("model")
                if (
                    isinstance(returned, str)
                    and len(returned) < 180
                    and gateway.key not in returned
                ):
                    meta["model"] = returned
                meta.update(usage=usage, estimated_usd=cost, cost_source=source)
                return raw, meta
            message = f"HTTP {status}"
            # Raw provider errors can contain account identifiers. Keep allowlisted categories only.
            if any(
                flag in res.text.lower()
                for flag in (
                    "exceededbudget",
                    "budget exceeded",
                    "over budget",
                    "budgetexceeded",
                )
            ):
                meta["error_code"] = "ExceededBudget"
                message += " ExceededBudget"
                break
            if status not in (408, 429, 500, 502, 503, 504):
                break
            hint = res.headers.get("retry-after", "")
            if hint.isdigit():
                pause = max(pause, int(hint))
            if pause > 60:
                break
        except (httpx.TransportError, UnicodeError) as exc:
            message = type(exc).__name__
        finally:
            elapsed = 1000 * (time.perf_counter() - mark)
            meta["remote_ms"] = 1000 * (time.perf_counter() - start)
            meta["history"].append(
                dict(status=status, ms=elapsed, reserved_usd=amount, estimated_usd=cost)
            )
            gateway.limits.finish(slot, status, elapsed, cost)
        if i < gateway.retries:
            time.sleep(pause)
    raise RemoteError(message, meta)


def chat_reserve(body, rates):
    if not rates:
        raise RemoteError(
            "Missing prices. Configure token rates before requesting inference."
        )
    # An intentionally large allowance for tokenizer overhead, including the schema.
    n = len(json.dumps(body, ensure_ascii=False).encode("utf8")) + 256
    return (n * rates[0] + body["max_completion_tokens"] * rates[1]) / 1_000_000
