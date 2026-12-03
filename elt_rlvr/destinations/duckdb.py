"""DuckDB: an area is one file, a copy of a template that holds the source tables.

Layout: runs/<id>/area/elt.duckdb. Only area/ is ever given to the attempt, so reports and grading files beside it
are out of reach. The file must be named elt.duckdb: DuckDB names the database after the file, and the task's SQL
says elt.<task>.<table>.

The attempt can put anything in that file, and a view runs inside OUR process when we read it. So every read works
on a private copy, attached to a separate in-memory session that may open that copy and nothing else.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
import stat
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from elt_rlvr.destinations.base import ID, Area, AttemptFault, Destination, DestinationDown
from elt_rlvr.tasks import REPO, Task, TaskError

DB = "elt"
MOUNT = "/warehouse"  # where a sandbox sees the area folder


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _s(text) -> str:
    return "'" + str(text).replace("'", "''") + "'"


class DuckDBDestination(Destination):
    name = "duckdb"
    display_name = "DuckDB"

    def __init__(self, runs: Path = REPO / "runs", read_seconds: float = 30, max_rows: int = 1_000_000,
                 max_bytes: int = 2 * 1024**3, min_free_bytes: int = 1024**3):
        self.runs = Path(runs).resolve()
        self.read_seconds, self.max_rows = read_seconds, max_rows
        self.max_bytes, self.min_free_bytes = max_bytes, min_free_bytes

    # ---- before the attempt: our own files, so failures here are never the attempt's fault

    def _template(self, task: Task) -> Path:
        """Build the source-only file once. Its name carries a hash of the sources, so edits make a new one."""
        if task.source_dir is None:
            raise TaskError(f"{task.name}: no source data, so no DuckDB template")
        files = [task.source_dir / "ddl.sql", *(task.source_dir / f"{t}.csv" for t in sorted(task.source_rows))]
        digest = hashlib.sha256(b"\0".join(f.read_bytes() for f in files)).hexdigest()[:12]
        out = self.runs / "templates" / f"{task.name}_{digest}.duckdb"
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp) / f"{DB}.duckdb"
            con = duckdb.connect(str(path))
            try:
                con.execute(f"create schema {_q(task.name)}; use {_q(task.name)}")
                con.execute(files[0].read_text())
                for f in files[1:]:
                    con.execute(f"insert into {_q(f.stem)} select * from read_csv({_s(f)}, header=true, all_varchar=true)")
            finally:
                con.close()
            path.chmod(0o444)
            os.replace(path, out)
        return out

    def health(self, task: Task) -> None:
        try:
            con = duckdb.connect(str(self._template(task)), read_only=True)
            try:
                for t, n in task.source_rows.items():
                    got = con.execute(f"select count(*) from {_q(task.name)}.{_q(t)}").fetchone()[0]
                    if got != n:
                        raise DestinationDown(f"template {task.name}.{t} has {got} rows, expected {n}")
            finally:
                con.close()
            free = shutil.disk_usage(self.runs).free
        except (duckdb.Error, OSError) as e:
            raise DestinationDown(f"template unusable: {e}") from e
        if free < self.min_free_bytes:
            raise DestinationDown(f"only {free} bytes free under {self.runs}")

    def create(self, task: Task, attempt_id: str) -> Area:
        if not ID.match(attempt_id):
            raise ValueError(f"bad attempt id {attempt_id!r}")
        area = Area(attempt_id, task.name, DB, self.runs / attempt_id)
        try:
            template = self._template(task)
            self._db(area).parent.mkdir(parents=True, exist_ok=False)  # an id is used once
            shutil.copyfile(template, self._db(area))
        except (duckdb.Error, OSError) as e:
            raise DestinationDown(f"cannot create area {attempt_id}: {e}") from e
        return area

    # ---- after the attempt: its file, so any failure here could be its doing

    def _db(self, area: Area) -> Path:
        return area.run_dir / "area" / f"{DB}.duckdb"

    def _copy(self, src: Path, dst: Path) -> None:
        # O_NOFOLLOW: a link could point at another database. O_NONBLOCK: a named pipe would hang us forever.
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise AttemptFault(f"{src.name} is not a regular file")  # backup: a pipe reads as empty
            if info.st_size > self.max_bytes:
                raise AttemptFault(f"{src.name} is larger than {self.max_bytes} bytes")
            fcntl.lockf(f, fcntl.LOCK_SH | fcntl.LOCK_NB)  # fails if a process still has it open for writing
            with open(dst, "wb") as out:
                shutil.copyfileobj(f, out)

    @contextmanager
    def _reader(self, area: Area):
        src = self._db(area)
        with tempfile.TemporaryDirectory(prefix="elt_read_") as tmp:
            path = Path(tmp) / f"{DB}.duckdb"
            con = None
            try:
                if src.parent.is_symlink():
                    raise AttemptFault("the area folder was replaced by a link")
                self._copy(src, path)
                wal = Path(f"{src}.wal")  # committed changes not yet folded into the main file
                if wal.is_symlink() or wal.exists():
                    self._copy(wal, Path(f"{path}.wal"))
                con = duckdb.connect(":memory:", config={
                    "python_enable_replacements": "false",  # backup: file access off already stops views reading our variables
                    "autoinstall_known_extensions": "false", "autoload_known_extensions": "false",
                    "memory_limit": "1GB", "max_temp_directory_size": "0B"})
                con.execute(f"set allowed_paths=[{_s(path)}, {_s(str(path) + '.wal')}]")
                con.execute("set enable_external_access=false")  # else a view can read the answer key
                con.execute(f"attach {_s(path)} as {DB} (read_only)")
                con.execute("set lock_configuration=true")  # backup: views cannot run SET
                timer = threading.Timer(self.read_seconds, con.interrupt)  # a view can run forever
                timer.start()
                try:
                    yield con
                finally:
                    timer.cancel()
            except (duckdb.Error, OSError) as e:
                raise AttemptFault(f"{type(e).__name__}: {str(e).splitlines()[0]}") from e
            finally:
                if con is not None:
                    con.close()

    def _rows(self, con, area: Area, table: str) -> tuple[list[str], list[str], list[tuple]]:
        cur = con.execute(f"select * from {DB}.{_q(area.task)}.{_q(table)}")
        names, types = [d[0] for d in cur.description], [str(d[1]) for d in cur.description]
        rows = cur.fetchmany(self.max_rows + 1)
        if len(rows) > self.max_rows:
            raise AttemptFault(f"{table} has more than {self.max_rows} rows")
        return names, types, rows

    def _kinds(self, con) -> dict[tuple[str, str], str]:
        sql = ("select schema_name, table_name, 'table' from duckdb_tables() where database_name = ? union all "
               "select schema_name, view_name, 'view' from duckdb_views() where database_name = ? and not internal")
        return {(s.lower(), t.lower()): k for s, t, k in con.execute(sql, [DB, DB]).fetchall()}

    def fetch(self, area: Area, table: str) -> pd.DataFrame:
        with self._reader(area) as con:
            names, _, rows = self._rows(con, area, table)
        return pd.DataFrame(rows, columns=names, dtype=object)  # object: pandas must not turn integers into floats

    def fingerprint(self, area: Area, tables: list[str]) -> dict[str, str]:
        out = {}
        for t in tables:
            try:
                with self._reader(area) as con:
                    kind = self._kinds(con).get((area.task.lower(), t.lower()))
                    if kind is None:
                        out[t] = "missing"
                        continue
                    names, types, rows = self._rows(con, area, t)
                lines = [repr((kind, names, types)), *sorted(map(repr, rows))]
                out[t] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
            except AttemptFault as e:
                out[t] = f"unreadable: {e}"
        return out

    def list_tables(self, area: Area) -> list[str]:
        with self._reader(area) as con:
            return sorted(f"{s}.{t}" for s, t in self._kinds(con))

    # ---- what the attempt is told

    def mounts(self, area: Area) -> dict[str, str]:
        return {str(self._db(area).parent): MOUNT}

    def _path(self, area: Area, inside_sandbox: bool) -> str:
        return f"{MOUNT}/{DB}.duckdb" if inside_sandbox else str(self._db(area))

    def agent_config(self, area: Area, inside_sandbox: bool = False) -> bytes:
        config = {"path": self._path(area, inside_sandbox), "database": DB, "schema": area.task}
        return yaml.safe_dump({"duckdb": {"config": config}}, sort_keys=False).encode()

    def dbt_profile(self, area: Area, inside_sandbox: bool = False) -> dict:
        target = {"type": "duckdb", "path": self._path(area, inside_sandbox), "schema": area.task, "threads": 1}
        return {"elt": {"target": "dev", "outputs": {"dev": target}}}

    def adapt_prompt(self, text: str) -> str:
        return re.sub(r"\b(?:Snowflake|Databricks|Redshift)\b", "DuckDB", text)

    def drop(self, area: Area) -> None:
        """Deletes runs/<id>/area only, and only when it really is inside our runs folder."""
        folder = self.runs / area.attempt_id / "area"
        if not ID.match(area.attempt_id) or area.run_dir != folder.parent or folder.parent.is_symlink():
            raise ValueError(f"refusing to delete {area.run_dir}")
        if folder.is_symlink():
            folder.unlink()
        elif folder.exists():
            shutil.rmtree(folder)
