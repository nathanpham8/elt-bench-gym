"""What an attempt's container may reach. Built from trusted inputs before the attempt starts, enforced by
ELT-Bench's own guard (agents/common/network_guard.py: a default-deny firewall inside the container's network
namespace, plus a default-deny HTTP proxy on the host).

Allowed, and nothing else:
- the warehouse's own endpoints, as its destination names them (Destination.network_endpoints);
- full mode only: the Airbyte server and the task's source services named in its config.yaml.

Different from ELT-Bench's build_network_policy on purpose:
- no model API endpoint: sampling happens outside the container;
- no flat-file URL hosts (Google Drive): Airbyte downloads those files, the container never needs to.
"""

from __future__ import annotations

from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.elt_bench import common

def build_policy(config: dict, mode: str, warehouse_endpoints: list[tuple[str, int]]):
    """An ELT-Bench NetworkPolicy for one attempt. `config` is the config.yaml we wrote, never one the attempt edited."""
    policy = common("network_policy")
    http, direct = set(map(tuple, warehouse_endpoints)), set()
    notes = ["HTTP(S) endpoints require the enforcing egress proxy; direct TCP is limited to native database protocols.",
             "No model API, package registry, code-hosting site, search service or flat-file host is permitted."]
    if mode == "full":
        sources = {k: v for k, v in config.items() if k != "flat_files"}
        try:
            policy._source_endpoints(sources, http, direct, notes)
        except policy.NetworkPolicyError as e:
            raise DestinationDown(f"cannot build the network allow-list: {e}") from None
    elif mode != "transform_only":
        raise ValueError(f"unknown mode {mode}")
    else:
        notes.append("Transformation-only mode excludes all Airbyte and source-system endpoints.")
    return policy.NetworkPolicy(sorted(http), sorted(direct), notes)
