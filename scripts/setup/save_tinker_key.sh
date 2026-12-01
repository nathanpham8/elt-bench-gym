#!/usr/bin/env bash
set -e
ENV=~/work/elt-bench-gym/.env
read -r -s -p "Paste your Tinker API key, then press Enter: " KEY; echo
[ -n "$KEY" ] || { echo "Key was empty. Run again."; exit 1; }
touch "$ENV"; sed -i '/^TINKER_API_KEY=/d' "$ENV"
echo "TINKER_API_KEY=$KEY" >> "$ENV"; chmod 600 "$ENV"
echo "Saved. Key length: ${#KEY}. Lines in .env: $(wc -l < "$ENV")"
