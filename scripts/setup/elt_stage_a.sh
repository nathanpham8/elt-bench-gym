#!/usr/bin/env bash
set -e
wait_for() { name=$1; shift; for i in $(seq 60); do if "$@" >/dev/null 2>&1; then echo "  $name ready"; return 0; fi; sleep 3; done; echo "  WARNING: $name not ready after 3 minutes"; }
source ~/venvs/elt/bin/activate
cd ~/work/ELT-Bench/setup
pip install -q -r requirements.txt
gdown 'https://drive.google.com/uc?id=1qVAzU3kgn_G72QQ4b5zt3e1hwkQcSgDq'
gdown 'https://drive.google.com/uc?id=1-Gv5g_Yg_YrR-NxH4s2tSEK3VhJQc2Q0'
gdown 'https://drive.google.com/uc?id=11vQqNEWXoPG6sjKytAn7TtFLDMiQa17I'
unzip -q -o data_api.zip -d ../elt-docker/rest_api
unzip -q -o data_db.zip -d ./
unzip -q -o gt.zip -d ../evaluation
cd ../elt-docker
docker compose up -d
docker network connect elt-docker_elt_network airbyte-abctl-control-plane 2>/dev/null || true
echo "Waiting for services..."
wait_for postgres env PGPASSWORD=testelt psql -h localhost -p 5433 -U postgres -c 'select 1'
wait_for localstack curl -sf http://localhost:4566/_localstack/health
wait_for rest-api curl -s -o /dev/null http://localhost:5005/
wait_for mongodb sh -c "docker exec elt-mongodb mongosh --quiet --eval 'rs.status().ok' | grep -q 1"
echo "STAGE A DONE"
docker ps --format 'table {{.Names}}\t{{.Status}}'
du -sh ~/work/ELT-Bench/setup/data
