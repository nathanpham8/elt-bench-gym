#!/usr/bin/env bash
# Saves our own Snowflake logins (isolation=per_attempt) in .env and the grader login where ELT-Bench expects it.
# Nothing about the account is stored in this repository: the account identifier is asked for (or taken from
# SNOWFLAKE_ACCOUNT), and the two folders can be set with ELT_GYM_DIR and ELT_BENCH_DIR.
set -e
GYM="${ELT_GYM_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
BENCH="${ELT_BENCH_DIR:-$HOME/work/ELT-Bench}"
ACCOUNT="${SNOWFLAKE_ACCOUNT:-}"
[ -n "$ACCOUNT" ] || read -r -p "Snowflake account identifier (ORGNAME-ACCOUNTNAME), then press Enter: " ACCOUNT
[ -n "$ACCOUNT" ] || { echo "No account identifier. Run again."; exit 1; }
read -r -s -p "Paste the AIRBYTE_USER token, then press Enter: " AGENT; echo
read -r -s -p "Paste the ELT_GRADER token, then press Enter: " GRADER; echo
[ -n "$AGENT" ] && [ -n "$GRADER" ] || { echo "A token was empty. Run again."; exit 1; }
cat > "$GYM/.env" <<EOF
SNOWFLAKE_ACCOUNT=$ACCOUNT
SNOWFLAKE_WAREHOUSE=AIRBYTE_WAREHOUSE
SNOWFLAKE_AGENT_USER=AIRBYTE_USER
SNOWFLAKE_AGENT_ROLE=AIRBYTE_ROLE
SNOWFLAKE_AGENT_PAT=$AGENT
SNOWFLAKE_GRADER_USER=ELT_GRADER
SNOWFLAKE_GRADER_ROLE=SYSADMIN
SNOWFLAKE_GRADER_PAT=$GRADER
EOF
cat > "$BENCH/setup/destination/snowflake_credential.json" <<EOF
{
  "account": "$ACCOUNT",
  "user": "ELT_GRADER",
  "password": "$GRADER",
  "role": "sysadmin",
  "warehouse": "AIRBYTE_WAREHOUSE"
}
EOF
chmod 600 "$GYM/.env" "$BENCH/setup/destination/snowflake_credential.json"
echo "Saved. Agent token length: ${#AGENT}, grader token length: ${#GRADER}"
