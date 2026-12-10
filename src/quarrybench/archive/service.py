from pathlib import Path

from .contracts import (Conflict, ContractError, MissingRecord, Pointer, Record,
                        checksum, digest, encode, identifier)
from .disk import atomic_write, exclusive, load_json


class Archive:
    """Store immutable typed objects and publish immutable human-readable names."""

    def __init__(self, root):
        self.root = Path(root)
        self.objects = self.root / 'objects'
        self.names = self.root / 'names'
        self.objects.mkdir(parents=True, exist_ok=True)
        self.names.mkdir(exist_ok=True)
        self.lease = self.root / '.publish.lock'

    def write(self, kind, body):
        identifier(kind, 'kind')
        if not isinstance(body, dict):
            raise ContractError('record body must be a JSON object')
        raw = encode({'kind': kind, 'body': body})
        key = digest(raw)
        target = self.objects / key
        if not target.exists():
            atomic_write(target, raw)
        return self.read(key, kind)

    def read(self, key, kind=None):
        target = self.objects / checksum(key)
        try:
            raw = target.read_bytes()
        except FileNotFoundError as error:
            raise MissingRecord(f'unknown object {key}') from error
        if digest(raw) != key:
            raise ContractError(f'checksum mismatch for {key}')
        obj = load_json(target, raw)
        stored_kind = identifier(obj.get('kind'), 'kind')
        if kind is not None and kind != stored_kind:
            raise ContractError(f'required kind {kind}, found {stored_kind}')
        if not isinstance(obj.get('body'), dict):
            raise ContractError('stored body must be an object')
        return Record(stored_kind, key, obj['body'])

    def name(self, name, record):
        self.read(record.key, record.kind)
        path = self.names / identifier(name, 'name')
        if len(name) == 64 and all(char in '0123456789abcdef' for char in name):
            raise ContractError('name conflicts with the object digest namespace')
        pointer = Pointer(name, record.kind, record.key)
        with exclusive(self.lease):
            if path.exists():
                saved = self.pointer(name)
                if saved != pointer:
                    raise Conflict(f'name {name} already refers to another record')
            else:
                atomic_write(path, encode(pointer.as_dict()))
        return pointer

    def pointer(self, name):
        obj = load_json(self.names / identifier(name, 'name'))
        if obj.get('name') != name:
            raise ContractError(f'pointer name mismatch for {name}')
        return Pointer(name, identifier(obj.get('kind')), checksum(obj.get('key')))

    def resolve(self, reference, kind):
        if isinstance(reference, str) and len(reference) == 64:
            try:
                checksum(reference)
            except ContractError:
                pass
            else:
                return self.read(reference, kind)
        pointer = self.pointer(reference)
        if pointer.kind != kind:
            raise ContractError(f'name {reference} has kind {pointer.kind}')
        return self.read(pointer.key, kind)

    def inventory(self, kind=None):
        if kind is not None:
            identifier(kind, 'kind')
        registered = []
        for path in sorted(self.names.iterdir()):
            if path.name.startswith('.') or not path.is_file():
                continue
            pointer = self.pointer(path.name)
            if kind is None or kind == pointer.kind:
                registered.append(pointer.as_dict())
        return registered


    def verify_named(self, name, kind=None):
        pointer = self.pointer(name)
        if kind is not None and kind != pointer.kind:
            raise ContractError(f'name {name} has kind {pointer.kind}, expected {kind}')
        record = self.read(pointer.key, pointer.kind)
        return {'pointer': pointer.as_dict(), 'payload_bytes': len(encode(record.body))}
