"""What an attempt's container may reach. Built from trusted inputs before the attempt starts, enforced by
ELT-Bench's own guard (agents/common/network_guard.py: a default-deny firewall inside the container's network
namespace, plus a default-deny HTTP proxy on the host).

Allowed, and nothing else:
- the Snowflake account's SQL endpoints, from SYSTEM$ALLOWLIST() (ELT-Bench's discover_snowflake_endpoints);
- full mode only: the Airbyte server and the task's source services named in its config.yaml.

Different from ELT-Bench's build_network_policy on purpose:
- no model API endpoint: sampling happens outside the container;
- no flat-file URL hosts (Google Drive): Airbyte downloads those files, the container never needs to.
"""

from __future__ import annotations

from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.elt_bench import common

_SNOWFLAKE: dict[str, list] = {}


def snowflake_endpoints(login: dict) -> list[tuple[str, int]]:
    """The account's SQL transport endpoints. Asked once per process with the grader's token: fixed per account."""
    account = login["SNOWFLAKE_ACCOUNT"]
    if account not in _SNOWFLAKE:
        policy = common("network_policy")
        try:
            _SNOWFLAKE[account] = policy.discover_snowflake_endpoints({
                "account": account, "user": login["SNOWFLAKE_GRADER_USER"], "password": login["SNOWFLAKE_GRADER_PAT"],
                "_connection_role": login.get("SNOWFLAKE_GRADER_ROLE") or "SYSADMIN",
                "_connection_warehouse": login.get("SNOWFLAKE_WAREHOUSE")})
        except policy.NetworkPolicyError as e:
            raise DestinationDown(f"cannot build the network allow-list: {e}") from None
    return _SNOWFLAKE[account]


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
