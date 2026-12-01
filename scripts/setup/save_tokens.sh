#!/usr/bin/env bash
set -e
read -r -s -p "Paste the AIRBYTE_USER token, then press Enter: " AGENT; echo
read -r -s -p "Paste the ELT_GRADER token, then press Enter: " GRADER; echo
[ -n "$AGENT" ] && [ -n "$GRADER" ] || { echo "A token was empty. Run again."; exit 1; }
cat > ~/work/elt-bench-gym/.env <<EOF
SNOWFLAKE_ACCOUNT=EAPWBNX-ST90044
SNOWFLAKE_WAREHOUSE=AIRBYTE_WAREHOUSE
SNOWFLAKE_AGENT_USER=AIRBYTE_USER
SNOWFLAKE_AGENT_ROLE=AIRBYTE_ROLE
SNOWFLAKE_AGENT_PAT=$AGENT
SNOWFLAKE_GRADER_USER=ELT_GRADER
SNOWFLAKE_GRADER_ROLE=SYSADMIN
SNOWFLAKE_GRADER_PAT=$GRADER
EOF
cat > ~/work/ELT-Bench/setup/destination/snowflake_credential.json <<EOF
{
  "account": "EAPWBNX-ST90044",
  "user": "ELT_GRADER",
  "password": "$GRADER",
  "role": "sysadmin",
  "warehouse": "AIRBYTE_WAREHOUSE"
}
EOF
chmod 600 ~/work/elt-bench-gym/.env ~/work/ELT-Bench/setup/destination/snowflake_credential.json
echo "Saved. Agent token length: ${#AGENT}, grader token length: ${#GRADER}"
