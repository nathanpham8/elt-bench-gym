#!/usr/bin/env bash
# Bring the machine back after a VM restart: Airbyte, the source services, and
# the S3 files LocalStack loses when it stops. Safe to rerun. Deletes nothing.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ELT_BENCH_DIR="${ELT_BENCH_DIR:-$HOME/work/ELT-Bench}"
PYTHON="${ELT_PYTHON:-$HOME/venvs/elt/bin/python}"
COMPOSE="$ELT_BENCH_DIR/elt-docker/docker-compose.yml"
NETWORK=elt-docker_elt_network
AIRBYTE=airbyte-abctl-control-plane

wait_for() { # name, seconds, command...
  local name=$1 limit=$2 start=$SECONDS; shift 2
  until "$@" >/dev/null 2>&1; do
    if (( SECONDS - start >= limit )); then
      echo "  $name NOT ready after ${limit}s" >&2
      exit 1
    fi
    sleep 3
  done
  echo "  $name ready"
}

echo "== Containers"
docker start "$AIRBYTE" >/dev/null
docker compose -f "$COMPOSE" start
if ! docker inspect -f '{{range $n, $_ := .NetworkSettings.Networks}}{{$n}} {{end}}' "$AIRBYTE" | grep -qw "$NETWORK"; then
  docker network connect "$NETWORK" "$AIRBYTE"
fi

echo "== Waiting for services"
wait_for postgres 120 docker exec elt-postgres pg_isready -U postgres
wait_for mongodb 120 docker exec elt-mongodb mongosh --quiet --eval 'if (rs.status().ok !== 1) quit(1)'
wait_for localstack 120 curl -sf http://localhost:4566/_localstack/health
# any HTTP answer counts: the API has no root page. It runs pip install on start.
wait_for rest-api 180 curl -s -o /dev/null http://localhost:5005/
wait_for airbyte 600 curl -sf http://localhost:8000/api/v1/health

echo "== S3 source files"
"$PYTHON" "$HERE/load_s3.py"
echo "== Up"
