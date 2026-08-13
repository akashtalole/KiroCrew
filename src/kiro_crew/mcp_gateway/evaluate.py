"""Run the pre-flight for servers whose verdict is missing or stale, and cache it.

This is the orchestration the layers below deliberately do not do: ``preflight``
knows how to provoke one server, ``verdict_cache`` knows how to remember, and
``shareability`` knows how to judge. This module decides WHICH servers are worth
paying for, which is a policy question and belongs in one place.

The policy: evaluate only what changed. A server whose execution identity
already has a cached verdict is skipped, so the steady-state cost of the whole
feature is a file read. A newly installed or upgraded MCP costs two spawns,
once.

Never called while rendering anything. The pre-flight spawns processes, so this
runs from the explicit probe action the operator already triggers — the same
action that already spawns every configured server.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from kiro_crew.mcp_gateway.hashing import hash_command, hash_effective_env
from kiro_crew.mcp_gateway.preflight import preflight
from kiro_crew.mcp_gateway.verdict_cache import CachedPreflight, CacheKey, VerdictCache, now

logger = logging.getLogger(__name__)

#: Ceiling on how many servers one pass will provoke. A machine that just had
#: twenty MCPs added should not spend forty spawns inside one request; the rest
#: are evaluated on the next pass, and until then they read as ``unknown``,
#: which is the honest answer.
MAX_EVALUATIONS_PER_PASS = 8


def cache_key_for(server: Any) -> CacheKey:
    """Execution identity of *server*, using the hashes ``PoolKey`` is built from.

    Env is hashed by the same helper the pool uses, so the rotating-secret
    exclusions apply identically — a credential rotation must not look like a
    different server here either.
    """
    args = list(server.args or [])
    env = getattr(server, "env", None)
    return CacheKey(
        server_name=server.name,
        command_args_hash=hash_command(server.command, args),
        env_hash=hash_effective_env(
            {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}
        ),
        # Resolved lazily and cheaply: the command string already encodes the
        # path, and a version probe here would double the spawn cost of a pass
        # whose whole point is to be cheap. An upgrade that changes the binary
        # in place is caught by the hazard ledger, not by this key.
        binary_version="",
    )


async def evaluate_new_servers(servers: list[Any], runtime_dir: Path) -> dict[str, CachedPreflight]:
    """Pre-flight the servers with no cached verdict; return every known verdict.

    *servers* are ``McpServerInfo`` objects. Returns name -> verdict for every
    server that has one, cached or freshly derived, so a caller can render
    without a second lookup.
    """
    from kiro_crew.mcp_gateway.verdict_cache import load_cache

    cache: VerdictCache = load_cache(runtime_dir)
    keys = {s.name: cache_key_for(s) for s in servers}
    cache.prune_to({k.as_str() for k in keys.values()})

    known: dict[str, CachedPreflight] = {}
    budget = MAX_EVALUATIONS_PER_PASS
    for server in servers:
        key = keys[server.name]
        hit = cache.get(key)
        if hit is not None:
            known[server.name] = hit
            continue
        if getattr(server, "disabled", False) or not getattr(server, "command", ""):
            # A disabled server must not be spawned (probing is the act consent
            # gates), and a server with no command has no stdio pipe to stub.
            continue
        if budget <= 0:
            continue
        budget -= 1
        result = await preflight(server)
        verdict = CachedPreflight(
            ran=result.ran,
            caller_sensitive=result.caller_sensitive,
            reasons=result.reasons,
            evaluated_at=now(),
        )
        cache.put(key, verdict)
        known[server.name] = verdict
        logger.info(
            "shareability: evaluated %s -> ran=%s caller_sensitive=%s",
            server.name, result.ran, result.caller_sensitive,
        )

    cache.flush()
    return known
