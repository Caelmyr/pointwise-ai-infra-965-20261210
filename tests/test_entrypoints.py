from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json

from quarrybench.__main__ import main
from quarrybench.http import route
from _corpus import Corpus


class TestEntrypoints(Corpus):
    def test_cli_runs_with_persisted_names(self):
        output = StringIO()
        with redirect_stdout(output):
            result = main(['--root',str(self.archive.root),'run','baseline','--width','2','--name','cli'])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())['accuracy'], '1/2')
        self.assertEqual(self.archive.pointer('cli').kind, 'score')

    def test_cli_structured_failure(self):
        error = StringIO()
        with redirect_stderr(error):
            result = main(['--root',str(self.archive.root),'call','issue','--json','{}'])
        self.assertEqual(result, 2)
        self.assertIn('invalid action', json.loads(error.getvalue())['error'])

    def test_http_publications_and_outcomes(self):
        status, output = route(self.archive, 'POST', '/api/run', b'{"reference":"baseline","width":1,"name":"api"}')
        self.assertEqual(status, 200)
        self.assertEqual(output['planned'], 6)
        status, items = route(self.archive, 'GET', '/api/outcomes?reference=api&start=5&limit=1')
        self.assertEqual(status, 200)
        self.assertEqual(items['outcomes'][0]['id'], 'f')

    def test_http_errors_and_route_methods(self):
        self.assertEqual(route(self.archive, 'GET', '/api/run')[0], 405)
        self.assertEqual(route(self.archive, 'GET', '/api/outcomes?limit=bad')[0], 400)
        self.assertEqual(route(self.archive, 'GET', '/api/score?reference=absent')[0], 404)
        _, routes = route(self.archive, 'GET', '/routes')
        self.assertIn({'path':'/api/run','method':'POST','description':'train and publish evaluation'}, routes['routes'])
