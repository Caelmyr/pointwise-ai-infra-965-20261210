import argparse
import json
from pathlib import Path
import sys

from .actions import ACTIONS, execute
from .archive.contracts import ContractError
from .archive.service import Archive
from .http import serve
from .intake.service import ingest, read_ndjson
from .workloads import bench, demo, fuzz


def parser():
    cli = argparse.ArgumentParser(description='QuarryBench model evaluation release desk')
    cli.add_argument('--root', default='.quarrybench', help='artifact directory')
    commands = cli.add_subparsers(dest='command', required=True)
    exercise = commands.add_parser('demo', help='build and run the sample corpus')
    exercise.add_argument('--fixtures', default='fixtures')
    performance = commands.add_parser('bench', help='measure release throughput')
    performance.add_argument('--samples', type=int, default=1500)
    performance.add_argument('--repeats', type=int, default=5)
    performance.add_argument('--width', type=int, default=16)
    random_check = commands.add_parser('fuzz', help='check shuffled inputs and masked loading')
    random_check.add_argument('--cases', type=int, default=35)
    random_check.add_argument('--seed', type=int, default=1384)
    call = commands.add_parser('call', help='invoke a release desk action with JSON')
    call.add_argument('action', choices=ACTIONS)
    group = call.add_mutually_exclusive_group()
    group.add_argument('--json', default='{}')
    group.add_argument('--input', type=Path)
    dataset = commands.add_parser('import-ndjson', help='import rows from a JSON lines file')
    dataset.add_argument('name')
    dataset.add_argument('path', type=Path)
    run = commands.add_parser('run', help='train and publish a manifest')
    run.add_argument('manifest')
    run.add_argument('--width', type=int, default=1)
    run.add_argument('--name')
    listener = commands.add_parser('serve', help='listen for HTTP requests')
    listener.add_argument('--host', default='127.0.0.1')
    listener.add_argument('--port', default=20550, type=int)
    return cli


def main(argv=None):
    cli = parser()
    opts = cli.parse_args(argv)
    try:
        if opts.command == 'bench':
            result = bench(opts.samples, opts.repeats, opts.width)
        elif opts.command == 'fuzz':
            result = fuzz(opts.cases, opts.seed)
        else:
            archive = Archive(opts.root)
            if opts.command == 'serve':
                serve(archive, opts.host, opts.port)
                return 0
            if opts.command == 'demo':
                result = demo(archive, opts.fixtures)
            elif opts.command == 'run':
                result = execute(archive, 'run', {'reference': opts.manifest, 'width': opts.width, 'name': opts.name})
            elif opts.command == 'import-ndjson':
                with opts.path.open(encoding='utf-8') as stream:
                    result = ingest(archive, read_ndjson(stream), opts.name)
            else:
                encoded = opts.input.read_text(encoding='utf-8') if opts.input else opts.json
                result = execute(archive, opts.action, json.loads(encoded))
    except (OSError, ContractError, json.JSONDecodeError, UnicodeError) as error:
        print(json.dumps({'error': str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
