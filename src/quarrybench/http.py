from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlsplit

from .actions import ACTIONS, execute
from .archive.contracts import Conflict, ContractError, MissingRecord, encode


BODY_LIMIT = 32 * 1024 * 1024
QUERY_INTEGERS = {'start', 'limit'}


def _query(raw):
    result = {}
    for field, values in parse_qs(raw, keep_blank_values=True, max_num_fields=15).items():
        if len(values) != 1:
            raise ContractError(f'expected one value for {field}')
        try:
            result[field] = int(values[0]) if field in QUERY_INTEGERS else values[0]
        except ValueError as error:
            raise ContractError(f'{field} must be an integer') from error
    return result


def route(archive, method, target, raw=b''):
    try:
        path = urlsplit(target)
        if method == 'GET' and path.path == '/healthz':
            return 200, {'status': 'ok', 'service': 'quarrybench'}
        if method == 'GET' and path.path == '/routes':
            return 200, {'routes': [{'path': '/api/' + key, 'method': action.method,
                                      'description': action.description} for key, action in ACTIONS.items()]}
        action = path.path.removeprefix('/api/')
        if not path.path.startswith('/api/') or action not in ACTIONS:
            return 404, {'error': 'no such route'}
        if method != ACTIONS[action].method:
            return 405, {'error': f'use {ACTIONS[action].method}'}
        payload = _query(path.query) if method == 'GET' else json.loads(raw)
        return 200, execute(archive, action, payload)
    except MissingRecord as error:
        return 404, {'error': str(error)}
    except Conflict as error:
        return 409, {'error': str(error)}
    except (ValueError, UnicodeError) as error:
        return 400, {'error': str(error)}


def serve(archive, host, port):
    class Request(BaseHTTPRequestHandler):
        def respond(self, status, body):
            data = encode(body) + b'\n'
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond(*route(archive, 'GET', self.path))

        def do_POST(self):
            try:
                body_size = int(self.headers.get('Content-Length', 0))
            except ValueError:
                self.respond(400, {'error': 'invalid Content-Length'})
                return
            if not 0 <= body_size <= BODY_LIMIT:
                self.respond(413, {'error': 'body length exceeds limit'})
                return
            self.respond(*route(archive, 'POST', self.path, self.rfile.read(body_size)))

    with ThreadingHTTPServer((host, port), Request) as server:
        server.serve_forever()
