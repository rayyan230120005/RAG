"""Redis-backed token bucket for protecting expensive LLM endpoints.

Redis executes the refill-and-consume operation atomically with Lua, so API
workers share one bucket per authenticated user. If Redis is unavailable, a
per-process in-memory bucket keeps local development usable; that fallback is
intentionally not distributed.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from redis import asyncio as aioredis

logger = logging.getLogger(__name__)

_REDIS_URL = os.getenv("REDIS_URL", "").strip()
_CAPACITY = max(1.0, float(os.getenv("ASK_BUCKET_CAPACITY", "2")))
_REFILL_PER_SECOND = max(0.001, float(os.getenv("ASK_BUCKET_REFILL_PER_SECOND", "0.4")))
_PREFIX = os.getenv("ASK_BUCKET_PREFIX", "rate:ask:bucket:")

# Redis server time avoids clock skew between application workers.
_CONSUME_SCRIPT = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now_parts = redis.call('TIME')
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
local values = redis.call('HMGET', key, 'tokens', 'updated_at')
local tokens = tonumber(values[1]) or capacity
local updated_at = tonumber(values[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - updated_at) * refill_rate)
local allowed = 0
local retry_after_ms = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry_after_ms = math.ceil((1 - tokens) / refill_rate * 1000)
end
redis.call('HSET', key, 'tokens', tokens, 'updated_at', now)
redis.call('EXPIRE', key, math.ceil(capacity / refill_rate * 2))
return {allowed, retry_after_ms}
"""

_redis = None
_redis_lock = asyncio.Lock()
_local_lock = asyncio.Lock()
_local_buckets: dict[str, tuple[float, float]] = {}


async def _get_redis():
    global _redis
    if not _REDIS_URL:
        return None
    if _redis is not None:
        return _redis
    async with _redis_lock:
        if _redis is None:
            candidate = aioredis.Redis.from_url(
                _REDIS_URL, decode_responses=False,
                socket_connect_timeout=1, socket_timeout=1,
            )
            try:
                await candidate.ping()
                _redis = candidate
            except Exception as exc:
                await candidate.aclose()
                logger.warning("Token bucket Redis unavailable; using local fallback: %s", exc)
    return _redis


async def _consume_local(key: str) -> tuple[bool, float]:
    now = time.monotonic()
    async with _local_lock:
        tokens, updated_at = _local_buckets.get(key, (_CAPACITY, now))
        tokens = min(_CAPACITY, tokens + max(0.0, now - updated_at) * _REFILL_PER_SECOND)
        if tokens >= 1.0:
            _local_buckets[key] = (tokens - 1.0, now)
            return True, 0.0
        retry_after = (1.0 - tokens) / _REFILL_PER_SECOND
        _local_buckets[key] = (tokens, now)
        return False, retry_after


async def consume_token(key: str) -> tuple[bool, float]:
    """Consume one token and return (allowed, retry_after_seconds)."""
    redis_client = await _get_redis()
    if redis_client is not None:
        try:
            allowed, retry_after_ms = await redis_client.eval(
                _CONSUME_SCRIPT, 1,
                f"{_PREFIX}{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}",
                _CAPACITY, _REFILL_PER_SECOND,
            )
            return bool(int(allowed)), max(0.0, float(retry_after_ms) / 1000.0)
        except Exception as exc:
            logger.warning("Token bucket Redis operation failed; using local fallback: %s", exc)
    return await _consume_local(key)


def reset_local_buckets() -> None:
    """Clear process-local buckets between isolated test cases."""
    _local_buckets.clear()
