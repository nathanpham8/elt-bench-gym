import os, snowflake.connector
env = dict(l.strip().split("=", 1) for l in open(os.path.join(os.path.dirname(__file__), "../../.env")) if "=" in l)
for who in ("AGENT", "GRADER"):
    try:
        c = snowflake.connector.connect(
            account=env["SNOWFLAKE_ACCOUNT"], user=env[f"SNOWFLAKE_{who}_USER"],
            password=env[f"SNOWFLAKE_{who}_PAT"], role=env[f"SNOWFLAKE_{who}_ROLE"],
            warehouse=env["SNOWFLAKE_WAREHOUSE"], login_timeout=30)
        print(who, "OK:", c.cursor().execute("select current_user(), current_role(), current_warehouse()").fetchone())
        c.close()
    except Exception as e:
        print(who, "FAILED:", str(e)[:300])
