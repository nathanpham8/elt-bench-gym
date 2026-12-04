import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption("--docker", action="store_true", help="run each scripted attempt in a container with no network")


import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def sweep_once():
    """Start every test session clean: remove what earlier runs left behind (Snowflake databases, roles and tokens;
    containers; Airbyte workspaces and Postgres logins of crashed full-mode attempts). Only things at least 90
    minutes old, so a session never removes the live attempts of another session running at the same time."""
    import datetime
    import subprocess

    from elt_rlvr import snowflake_login
    age = 90
    try:
        from elt_rlvr.destinations.snowflake import SnowflakeDestination

        # with our own logins: the mode that also leaves roles and tokens behind. On a stock setup: databases only.
        dest = SnowflakeDestination(isolation="per_attempt" if snowflake_login.load() is not None else "shared")
        dest.sweep(min_age_minutes=age)
        now = datetime.datetime.now(datetime.timezone.utc)
        listed = subprocess.run(["docker", "ps", "-a", "--filter", "label=elt_attempt", "--format", "{{.ID}} {{.CreatedAt}}"],
                                capture_output=True, text=True).stdout.splitlines()
        old = [line.split()[0] for line in listed if (now - datetime.datetime.strptime(
            " ".join(line.split()[1:4]), "%Y-%m-%d %H:%M:%S %z")).total_seconds() > 60 * age]
        if old:
            subprocess.run(["docker", "rm", "-f", *old], capture_output=True)
        import yaml

        from elt_rlvr import airbyte, full
        from elt_rlvr.tasks import elt_bench_dir
        config = yaml.safe_load((elt_bench_dir() / "inputs/human_resources/config.yaml").read_text())
        full.sweep(dest, airbyte.Airbyte.from_config(config), min_age_minutes=age)
    except Exception:  # noqa: BLE001: no Snowflake, Docker or Airbyte here; the credentialed tests will skip themselves
        pass
