#!/usr/bin/env bash
source ~/venvs/elt/bin/activate
cd ~/work/ELT-Bench/setup
export S=$PWD
echo "== 1. Load human_resources first =="
(cd sources/human_resources && bash data.sh "$S")
echo "== 2. Register the custom API connector in Airbyte =="
python setup_airbyte.py && {
  echo "== 3. Generate per-task input folders =="
  python write_config.py --destination snowflake
}
echo "== 4. Start bulk load of the other 99 tasks in the background =="
nohup bash -c '
  cd sources
  for d in $(ls | grep -v "^human_resources$"); do (cd "$d" && bash data.sh "$S"); echo "Loaded: $d"; done
  cd ..
  python mongo.py --path "$S"
  echo "BULK LOAD DONE"
' > ~/work/elt_bulk_load.log 2>&1 &
echo "== Checks =="
PGPASSWORD=testelt psql -h localhost -p 5433 -U postgres -d human_resources -At -c "select 'employee rows: ' || count(*) from employee"
AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_DEFAULT_REGION=us-west-2 aws --endpoint-url=http://localhost:4566 s3 ls s3://human-resources-bucket/
echo "input folders: $(ls ~/work/ELT-Bench/inputs 2>/dev/null | wc -l)"
ls ~/work/ELT-Bench/inputs/human_resources 2>/dev/null
df -h / | tail -1
