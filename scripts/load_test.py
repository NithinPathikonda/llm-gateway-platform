"""Measure the gateway's own delay while many users send streaming requests.

Every user repeats one question, so after the first request the answers come from the
cache. This tests our code (auth, limits, privacy, budget, cache and streaming) without
using up the providers' free quotas. It does not measure how fast the models are.

Usage:
    GATEWAY_URL=https://your-gateway uv run python scripts/load_test.py --users 50 --seconds 35
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import time
from dataclasses import dataclass

import httpx

QUESTION = "In one sentence, what is a tomato?"
CACHE_SAVE_WAIT_S = 3.0  # the first answer is cached in the background
START_SPREAD_S = 2.0
TARGET_P95_MS = 50


@dataclass(frozen=True)
class Result:
    """Outcome of one streaming request."""

    complete: bool
    cache_hit: bool
    overhead_ms: int | None


def percentile(values: list[int], fraction: float) -> int:
    """Return the value below which about ``fraction`` of the sorted values fall."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


async def send_stream(client: httpx.AsyncClient, headers: dict[str, str]) -> Result:
    """Send one streaming request and read it to the end."""
    body = {
        "model": "auto",
        "stream": True,
        "messages": [{"role": "user", "content": QUESTION}],
    }
    try:
        response = await client.post("/v1/chat/completions", headers=headers, json=body)
    except httpx.HTTPError:
        return Result(complete=False, cache_hit=False, overhead_ms=None)
    overhead = response.headers.get("x-tomato-overhead-ms")
    return Result(
        complete=response.status_code == 200 and "data: [DONE]" in response.text,
        cache_hit=response.headers.get("x-tomato-cache") == "HIT",
        overhead_ms=int(overhead) if overhead is not None else None,
    )


async def run(base_url: str, users: int, seconds: float) -> int:
    """Run the test, print a summary, and return 0 only if the target was met."""
    limits = httpx.Limits(max_connections=users + 10)
    async with httpx.AsyncClient(base_url=base_url, timeout=45, limits=limits) as client:
        # Each user sends at most about one request a second, so this limit is never reached.
        team = await client.post("/api/eval/team", json={"rpm": users * 60 + 60})
        team.raise_for_status()
        headers = {"Authorization": f"Bearer {team.json()['api_key']}"}

        if not (await send_stream(client, headers)).complete:
            print("The first request failed, so the test did not start.")
            return 1
        await asyncio.sleep(CACHE_SAVE_WAIT_S)

        results: list[Result] = []
        stop_at = time.monotonic() + seconds

        async def user(index: int) -> None:
            # Spread the starts: real users do not all press Enter in the same instant.
            await asyncio.sleep(START_SPREAD_S * index / users)
            while time.monotonic() < stop_at:
                results.append(await send_stream(client, headers))
                await asyncio.sleep(random.uniform(1, 3))

        await asyncio.gather(*(user(index) for index in range(users)))

    delays = [r.overhead_ms for r in results if r.overhead_ms is not None]
    complete = sum(r.complete for r in results)
    print(f"{users} users, {len(results)} requests, {complete} complete, "
          f"{sum(r.cache_hit for r in results)} from cache")
    if not delays:
        print("No delay was reported.")
        return 1
    p95 = percentile(delays, 0.95)
    print(f"Added delay: p50 {percentile(delays, 0.5)} ms, p95 {p95} ms, max {max(delays)} ms")
    return 0 if complete == len(results) and p95 < TARGET_P95_MS else 1


def main() -> None:
    """Read the command line and run the load test."""
    parser = argparse.ArgumentParser(description="Measure the gateway's added delay.")
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=35)
    args = parser.parse_args()
    if args.users < 1 or args.seconds <= 0:
        parser.error("--users and --seconds must be positive")
    base_url = os.environ.get("GATEWAY_URL", "http://localhost:8000").rstrip("/")
    raise SystemExit(asyncio.run(run(base_url, args.users, args.seconds)))


if __name__ == "__main__":
    main()
