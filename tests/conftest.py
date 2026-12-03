import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption("--docker", action="store_true", help="run each scripted attempt in a container with no network")


import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def sweep_snowflake_once():
    """Start every test session clean: remove attempt tokens, roles and databases left by earlier runs, and any
    attempt container. Once per session, never per test: a sweep also removes attempts that are still running."""
    import subprocess

    from elt_rlvr import snowflake_login
    if snowflake_login.load() is None:
        return
    try:
        from elt_rlvr.destinations.snowflake import SnowflakeDestination
        SnowflakeDestination().sweep()
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", "label=elt_attempt"], capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    except Exception:  # noqa: BLE001: no Snowflake or no Docker here; the credentialed tests will skip themselves
        pass
