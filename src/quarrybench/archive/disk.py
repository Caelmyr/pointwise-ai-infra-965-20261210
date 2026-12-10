from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import ContractError, MissingRecord


def load_json(path, raw=None):
    try:
        obj = json.loads(path.read_bytes() if raw is None else raw)
    except FileNotFoundError as error:
        raise MissingRecord(f'no record {path.name}') from error
    except (ValueError, UnicodeError) as error:
        raise ContractError(f'invalid JSON at {path.name}') from error
    if not isinstance(obj, dict):
        raise ContractError(f'expected object at {path.name}')
    return obj


def atomic_write(path, raw):
    with NamedTemporaryFile(dir=path.parent, prefix='.incoming-', delete=False) as fresh:
        staged = Path(fresh.name)
        try:
            fresh.write(raw)
            fresh.flush()
            os.fsync(fresh.fileno())
            os.replace(staged, path)
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            staged.unlink(missing_ok=True)


@contextmanager
def exclusive(path):
    with path.open('ab') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)
