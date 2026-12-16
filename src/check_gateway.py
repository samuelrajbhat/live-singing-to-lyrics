"""Minimal route checks only, no held-out samples or full experiment."""

import argparse
from pathlib import Path

import httpx

from .io_utils import read_json, utc, write_json
from .llm_client import BASE, Gateway
from .providers import provider
from .remote import RemoteError


def check(out, models, providers):
    if out.exists():
        raise FileExistsError(out)
    g = Gateway()
    if models is None:
        models = [g.primary, g.light]
    c = read_json("experiments/transcription.json")
    for key, alias in g.cloud_models.items():
        c["available"][key]["model"] = alias
    result = {
        "timestamp": utc(),
        "checks": {},
        "base": g.base,
        "authentication": "Authorization Bearer",
    }
    try:
        spec = httpx.get(BASE + "/openapi.json", timeout=15).json()["paths"]
        result["routes"] = {
            p: {
                k: {
                    "request": list(v.get("requestBody", {}).get("content", {})),
                    "success": list(
                        v.get("responses", {}).get("200", {}).get("content", {})
                    ),
                }
                for k, v in spec[p].items()
                if k in ("post", "get")
            }
            for p in (
                "/models",
                "/chat/completions",
                "/audio/transcriptions",
                "/search",
                "/search_tools/list",
                "/embeddings",
            )
            if p in spec
        }
    except ValueError, KeyError, httpx.HTTPError:
        result["schema_error"] = "OpenAPI unavailable"
    try:
        result["discovery"] = g.discover()
    except RemoteError as exc:
        result["discovery"] = {"error": str(exc), "metadata": exc.meta}
        write_json(out, result)
        return result
    try:
        result["search_tools"] = g.search_tools()
    except RemoteError as exc:
        result["search_tools"] = {"error": str(exc), "metadata": exc.meta}
    result["limits"] = g.limits.summary()
    write_json(out, result)
    for name in [*models, *providers]:
        is_audio = name in providers
        model = c["available"][name]["model"] if is_audio else name
        try:
            if is_audio:
                entry = provider(name, c, g).probe(result["discovery"])
            else:
                client = Gateway(name, limits=g.limits)
                entry = client.validate_chat(result["discovery"])
                entry.pop("discovery")
            entry["status"] = "validated"
        except RemoteError as exc:
            entry = dict(status="unavailable", error=str(exc), metadata=exc.meta)
        result["checks"][model] = entry
        result["limits"] = g.limits.summary()
        write_json(out, result)
        print(model, entry["status"], entry.get("error", ""), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--providers", nargs="*", default=["gemini", "audio_chat"])
    args = parser.parse_args()
    result = check(args.out, args.models, args.providers)
    if result["discovery"].get("error") or any(
        x["status"] != "validated" for x in result["checks"].values()
    ):
        raise SystemExit(1)
