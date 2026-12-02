"""Snowflake: the interface is fixed here, the code comes in build step 3.

create: clone the template into database ATTEMPT_<id> with prepare_destination(..., source_database=...),
using a role and token limited to that database.
"""

from elt_rlvr.destinations.base import Destination


class SnowflakeDestination(Destination):
    name = "snowflake"
    folds_unquoted_to = "upper"

    def _later(self, *args, **kwargs):
        raise NotImplementedError("Snowflake destination: build step 3")

    health = create = fetch = fingerprint = list_tables = agent_config = dbt_profile = adapt_prompt = drop = _later
