from dataclasses import dataclass
import hashlib
import json
import re


class ContractError(ValueError):
    pass


class MissingRecord(ContractError):
    pass


class Conflict(ContractError):
    pass


_IDENTIFIER = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z')
_DIGEST = re.compile(r'[a-f0-9]{64}\Z')


def identifier(value, field='identifier'):
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ContractError(f'invalid {field}: {value!r}')
    return value


def checksum(value):
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ContractError(f'invalid digest: {value!r}')
    return value


def encode(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError) as error:
        raise ContractError('record is not canonical JSON') from error


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Record:
    kind: str
    key: str
    body: dict

    def envelope(self):
        return {'kind': self.kind, 'body': self.body}


@dataclass(frozen=True)
class Pointer:
    name: str
    kind: str
    key: str

    def as_dict(self):
        return {'name': self.name, 'kind': self.kind, 'key': self.key}
