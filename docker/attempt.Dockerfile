# Sandbox for local attempts: dbt and DuckDB only. Built once (needs internet then); attempts run with no network.
FROM python:3.11-slim
COPY requirements-attempt.txt /tmp/requirements-attempt.txt
RUN pip install --no-cache-dir -r /tmp/requirements-attempt.txt && rm /tmp/requirements-attempt.txt
