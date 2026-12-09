"""``extra_body`` shaping for auxiliary requests: destination extras and MoA slot routing.

Moved out of ``agent/auxiliary_client.py`` unchanged (it was over its line cap); the callers
still read both names from that module.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# OpenRouter provider-routing keys an entry under ``provider_routing.models`` may set.
_SLOT_ROUTING_KEYS = ("only", "ignore", "order", "sort", "require_parameters", "data_collection")
_MOA_TASKS = ("moa_reference", "moa_aggregator")


def _with_custom_endpoint_extra_body(
    extra_body: Optional[dict], provider: str, model: Optional[str], base_url: Optional[str],
) -> Optional[dict]:
    """Layer the destination custom provider's ``extra_body`` UNDER the task/caller body.

    The main agent merges a ``custom_providers`` / ``providers:`` entry's ``extra_body`` into every
    request to that endpoint (``agent_init._merge_custom_provider_extra_body``); an aux request routed
    to the same entry must carry it too, or a proxy that 400s without e.g. a ``user`` field breaks
    smart approval, titles and compression (#103738). Resolved per destination with the agent's own
    matcher, so a fallback to another provider never inherits it; ``auxiliary.<task>.extra_body`` and
    caller keys win on conflict, as request_overrides win over the entry on the main path."""
    if not base_url:
        return extra_body
    try:
        from agent.agent_init import _custom_provider_extra_body_for_agent
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        inherited = _custom_provider_extra_body_for_agent(
            provider=provider or "", model=model or "", base_url=str(base_url),
            custom_providers=get_compatible_custom_providers(load_config_readonly()),
        )
    except Exception:
        logger.debug("custom provider extra_body lookup failed for aux request", exc_info=True)
        return extra_body
    if not inherited:
        return extra_body
    return {**inherited, **(extra_body or {})}


def apply_slot_provider_routing(extra_body: dict[str, Any], *, task: Optional[str], model: str,
                                base_url: Optional[str]) -> dict[str, Any]:
    """Add the slot model's ``provider_routing.models`` entry to a MoA OpenRouter request.

    MoA slots call ``call_llm`` as auxiliary work, so the routing carried by the agent (the virtual
    ``moa`` provider's model) names no real destination: only the slot's own model can match an
    entry. Reads ``models`` alone — the flat ``provider_routing`` block stays main-agent-only, as
    every other aux task does. An explicit ``auxiliary.<task>.extra_body.provider`` or caller
    override wins, so ``setdefault`` never rewrites a user's pin.
    """
    if task not in _MOA_TASKS or not base_url:
        return extra_body
    from utils import base_url_host_matches
    if not base_url_host_matches(str(base_url), "openrouter.ai"):
        return extra_body
    try:
        from agent.chat_completion_helpers import _validated_openrouter_provider_sort
        from hermes_cli.config import load_config_readonly
        from hermes_constants import resolve_per_model_provider_routing
        routing = load_config_readonly().get("provider_routing") or {}
        models = routing.get("models") if isinstance(routing, dict) else None
        entry = resolve_per_model_provider_routing(model, models)
        # A fresh dict: the entry belongs to the cached config and must not be mutated.
        preferences = {k: entry[k] for k in _SLOT_ROUTING_KEYS if entry.get(k)}
        if "sort" in preferences:
            sort = _validated_openrouter_provider_sort(preferences["sort"])
            if sort:
                preferences["sort"] = sort
            else:
                del preferences["sort"]
    except Exception:
        logger.debug("MoA slot provider routing lookup failed for %s", model, exc_info=True)
        return extra_body
    if preferences:
        extra_body.setdefault("provider", preferences)
    return extra_body
