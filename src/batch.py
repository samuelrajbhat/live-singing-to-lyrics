"""Bounded ordered work queue. Stop scheduling requests after a hard failure."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


def fatal(meta):
    return bool(
        meta.get("limit")
        or meta.get("error_code") == "ExceededBudget"
        or meta.get("http_status") in (401, 402, 403, 404, 405, 413, 422, 429)
    )


def batch(rows, worker, workers):
    pending = deque()
    source = iter(rows)
    blocked = False
    consecutive_errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < workers and not blocked:
                x = next(source, None)
                if x is None:
                    break
                pending.append(pool.submit(worker, x))
            if not pending:
                break
            result = pending.popleft().result()
            consecutive_errors = consecutive_errors + 1 if result.get("error") else 0
            if consecutive_errors >= 3 or (
                result.get("error") and fatal(result["metadata"])
            ):
                blocked = True
            yield result


def offline_reason(probes, model):
    if not probes:
        return "Offline run. No inference requested."
    entry = probes.get("checks", {}).get(model, {})
    return entry.get("error") or "Offline run. No inference requested."
