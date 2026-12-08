"""Queue finalized lab exports for a separate, retryable Google Drive copy."""

import argparse
import fcntl
import filecmp
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import time
from contextlib import contextmanager

log = logging.getLogger("nemesis.test_exports")
KINDS = ("camera", "match", "sim2real", "analysis", "diagnostics")


def _config():
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        settings = json.loads((base / "nemesis/test-exports.json").read_text())
    except FileNotFoundError:
        return None
    remote = settings.get("remote") if isinstance(settings, dict) else None
    if not isinstance(remote, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+:", remote):
        raise ValueError("set remote to a folder-rooted rclone remote name followed by ':'")
    return remote


def _state_dir():
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return base / "nemesis/test-exports"


@contextmanager
def _database():
    directory = _state_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(directory / "queue.sqlite3", timeout=2)
    try:
        db.row_factory = sqlite3.Row
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    remote TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    source TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    state TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    retry_at REAL NOT NULL DEFAULT 0,
                    error TEXT,
                    batch TEXT,
                    PRIMARY KEY (remote, destination)
                )
            """)
            yield db
    finally:
        db.close()


def _signature(source):
    info = source.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected a regular file: {source}")
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def _destination(kind, group, source):
    label = re.sub(r"[^a-zA-Z0-9._-]+", "_", group.name).strip("._") or "export"
    identifier = hashlib.sha256(os.fsencode(group)).hexdigest()[:16]
    relative = source.relative_to(group) if source.is_relative_to(group) and source != group else Path(source.name)
    return f"{kind}/{label[:80]}-{identifier}/{relative.as_posix()}"


def _available_files(files):
    for filename in files:
        try:
            source = Path(filename).resolve()
            signature = _signature(source)
        except (OSError, RuntimeError, ValueError) as error:
            log.warning("Could not queue %s for Drive: %s", filename, error)
            continue
        yield source, signature


def _register(db, remote, kind, group, files, batch=None):
    for source, signature in files:
        db.execute("""
            INSERT INTO files (remote, destination, source, signature, state, batch)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (remote, destination) DO UPDATE SET
                source = excluded.source, signature = excluded.signature, state = excluded.state,
                attempts = 0, retry_at = 0, error = NULL, batch = excluded.batch
            WHERE files.signature != excluded.signature OR files.source != excluded.source
        """, (remote, _destination(kind, group, source), str(source), signature,
              "held" if batch else "pending", str(batch) if batch else None))


def queue_files(kind, group, files):
    """Register explicit, closed files. An upload problem never fails the local export."""
    if os.environ.get("NEMESIS_SKIP_TEST_EXPORTS") == "1":
        return
    try:
        remote = _config()
        if remote is None:
            return
        available = list(_available_files(files))
        if not available:
            return
        group = Path(group).resolve()
        managed_run = os.environ.get("NEMESIS_TEST_EXPORT_RUN")
        batch = Path(managed_run).resolve() if managed_run else None
        if batch and all(source.is_relative_to(batch) for source, _ in available):
            kind, group = "sim2real", batch
        else:
            batch = None
        with _database() as db:
            _register(db, remote, kind, group, available, batch)
    except (OSError, ValueError, sqlite3.Error) as error:
        log.warning("Saved locally. Could not queue test export for Drive (%s): %s", group, error)


def release_run(folder):
    """Publish one SIM2REAL batch after the runner has joined its children."""
    if os.environ.get("NEMESIS_SKIP_TEST_EXPORTS") == "1":
        return
    remote = _config()
    if remote is None:
        return
    folder = folder.resolve()
    logs = _available_files((folder / "logs").glob("*.log"))
    with _database() as db:
        _register(db, remote, "sim2real", folder, logs)
        db.execute("""UPDATE files SET state = 'pending', batch = NULL
                      WHERE remote = ? AND batch = ? AND state = 'held'""", (remote, str(folder)))


def _upload_one(row):
    source = Path(row["source"])
    if _signature(source) != row["signature"]:
        raise ValueError("local file changed after it was queued")
    destination = row["remote"] + row["destination"]
    # rclone compares existing files by hash and checks the uploaded copy by hash.
    result = subprocess.run(
        ["rclone", "copyto", "--checksum", "--retries", "1", str(source), destination],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip()[-1500:] or f"rclone exited with {result.returncode}")
    if _signature(source) != row["signature"]:
        raise ValueError("local file changed during upload")


def upload():
    remote = _config()
    if remote is None:
        return
    with _database() as db:
        with (_state_dir() / "uploader.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            rows = db.execute("""
                SELECT * FROM files WHERE remote = ? AND state IN ('pending', 'failed') AND retry_at <= ?
                ORDER BY retry_at, destination
            """, (remote, time.time())).fetchall()
            for row in rows:
                error = None
                try:
                    _upload_one(row)
                except (OSError, ValueError) as exc:
                    error = str(exc)
                    log.warning("Drive upload failed for %s: %s", row["destination"], error)
                attempts = row["attempts"] + 1
                retry_at = time.time() + min(900, 30 * 2 ** min(attempts - 1, 5)) if error else 0
                with db:
                    db.execute("""
                        UPDATE files SET state = ?, error = ?, attempts = ?, retry_at = ?
                        WHERE remote = ? AND destination = ? AND signature = ? AND source = ?
                    """, ("failed" if error else "uploaded", error, attempts, retry_at,
                          remote, row["destination"], row["signature"], row["source"]))


def status():
    remote = _config()
    print(f"Drive remote: {remote or 'disabled'}")
    with _database() as db:
        rows = db.execute("SELECT * FROM files ORDER BY state, remote, destination").fetchall()
    if not rows:
        print("No test exports queued.")
    for row in rows:
        error = f" ({row['error']})" if row["error"] else ""
        print(f"{row['state']:8} {row['source']} -> {row['remote']}{row['destination']}{error}")


def retry():
    remote = _config()
    if remote is None:
        raise ValueError("set up Drive before retrying uploads")
    with _database() as db:
        db.execute("UPDATE files SET retry_at = 0 WHERE remote = ? AND state = 'failed'", (remote,))
    upload()


def import_zorro(folder, files, kind):
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        raise ValueError(f"expected an existing session folder: {folder}")
    sources = [path.resolve(strict=True) for path in files]
    if any(not path.is_file() or path.suffix.lower() != ".csv" for path in sources):
        raise ValueError("select Zorro CSV files")
    if len({path.name for path in sources}) != len(sources):
        raise ValueError("select files with distinct names")
    target = folder / "zorro_logs"
    target.mkdir(exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"expected a regular directory: {target}")
    completed = []
    try:
        for source in sources:
            output = target / source.name
            if output.is_symlink():
                raise ValueError(f"expected a regular file: {output}")
            if output.exists():
                if not filecmp.cmp(source, output, shallow=False):
                    raise ValueError(f"a different file already exists: {output}")
            else:
                with tempfile.NamedTemporaryFile(dir=target, suffix=".tmp") as temp:
                    shutil.copyfile(source, temp.name)
                    os.link(temp.name, output)
            completed.append(output)
            print(f"Saved {output}")
    finally:
        queue_files(kind, folder, completed)


def record_bag(folder):
    """Forward terminal shutdown to ROS and wait for the bag index to be written."""
    child = None
    stop_signal = None
    forward_stop = False
    try:
        interactive = os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp()
    except OSError:
        interactive = False

    def interrupt_child():
        nonlocal forward_stop
        if forward_stop and child is not None:
            forward_stop = False
            child.send_signal(signal.SIGINT)

    def stop(signum, _frame):
        nonlocal stop_signal, forward_stop
        if stop_signal is None:
            stop_signal = signum
            # An interactive Ctrl-C already reaches the foreground ROS process.
            forward_stop = signum == signal.SIGTERM or not interactive or child is None
            interrupt_child()

    new_bag = not folder.exists()
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        child = subprocess.Popen(
            ["ros2", "bag", "record", "-a", "-o", str(folder), "--max-bag-size", "1000000000"],
            start_new_session=not interactive,
        )
        interrupt_child()
        code = child.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    metadata = folder / "metadata.yaml"
    recordings = sorted([*folder.glob("*.mcap"), *folder.glob("*.db3")])
    if new_bag and code in (0, -signal.SIGINT, 128 + signal.SIGINT) and recordings and metadata.is_file():
        queue_files("match", folder, [metadata, *recordings])
    return (128 + stop_signal) if stop_signal else (code if code >= 0 else 128 - code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("upload", "status", "retry"):
        commands.add_parser(command)
    queue = commands.add_parser("queue")
    queue.add_argument("kind", choices=KINDS)
    queue.add_argument("group", type=Path)
    queue.add_argument("files", nargs="+", type=Path)
    radio = commands.add_parser("import-zorro")
    radio.add_argument("session", type=Path)
    radio.add_argument("files", nargs="+", type=Path)
    radio.add_argument("--kind", choices=("camera", "match", "sim2real"), default="camera")
    for command in ("release-run", "record-bag"):
        commands.add_parser(command).add_argument("folder", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "queue":
            queue_files(args.kind, args.group, args.files)
        elif args.command == "import-zorro":
            import_zorro(args.session, args.files, args.kind)
        elif args.command == "release-run":
            release_run(args.folder)
        elif args.command == "record-bag":
            return record_bag(args.folder)
        elif args.command == "upload":
            upload()
        elif args.command == "status":
            status()
        elif args.command == "retry":
            retry()
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Test exports: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
