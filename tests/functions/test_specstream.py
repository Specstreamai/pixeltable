import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

import pixeltable as pxt
from pixeltable.config import Config
from pixeltable.functions import specstream
from pixeltable.runtime import reset_runtime

from ..utils import pxt_raises, rerun_on_network_error, skip_test_if_no_client, validate_update_status

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')

_QUERY = 'What is the Pixeltable Python library for?'
_URL = 'https://pixeltable.com/'
_MISSING_URL = 'https://pixeltable.com/no-such-page-6f3a1c'
_TEST_KEY = 'test-key'

_SEARCH_DATA: dict[str, Any] = {
    'request_id': 'req_search',
    'query': _QUERY,
    'took_ms': 412,
    'price_usd': 0.001,
    'sources': [
        {
            'url': _URL,
            'title': 'Pixeltable',
            'snippet': 'Multimodal tables for AI.',
            'site': 'pixeltable.com',
            'published': None,
            'highlights': ['Multimodal tables for AI.'],
            'excerpt': None,
        },
        # the service can return a source without a URL, which the UDF drops
        {'title': 'No URL', 'snippet': 'Nothing to cite.'},
    ],
}

_EXTRACT_DATA: dict[str, Any] = {
    'request_id': 'req_extract',
    'took_ms': 900,
    'price_usd': 0.0008,
    'results': [
        {
            'url': _URL,
            'status': 'ok',
            'title': 'Pixeltable',
            'text': '# Pixeltable',
            'text_truncated': False,
            'published': None,
            'final_url': _URL,
        }
    ],
}


class _Endpoint:
    """A stand-in for the SpecStream REST API, which serves each request the next of the given replies.

    `requests` records each request's path, headers and JSON body, so that a test can check what the UDF sent.
    """

    replies: list[tuple[int, Any]]
    requests: list[dict[str, Any]]

    def __init__(self, replies: list[tuple[int, Any]]):
        self.replies = replies
        self.requests = []

    def handler(self) -> type[BaseHTTPRequestHandler]:
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                endpoint.requests.append({'path': self.path, 'headers': dict(self.headers), 'body': body})
                status, reply = endpoint.replies[min(len(endpoint.requests), len(endpoint.replies)) - 1]
                payload = (reply if isinstance(reply, str) else json.dumps(reply)).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return Handler


@contextlib.contextmanager
def _configure(tmp_path: Path, api_key: str | None, config: str = '') -> Iterator[pytest.MonkeyPatch]:
    """Reconfigure the `specstream` client, from a config file of the test's own so the developer's supplies nothing."""
    project_root = Config.get().project_root
    config_file = tmp_path / 'config.toml'
    config_file.write_text(config)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv('PIXELTABLE_CONFIG', str(config_file))
            if api_key is None:
                mp.delenv('SPECSTREAM_API_KEY', raising=False)
            else:
                mp.setenv('SPECSTREAM_API_KEY', api_key)
            Config.init(reinit=True, project_root=project_root)
            reset_runtime()
            yield mp
    finally:
        reset_runtime()
        Config.init(reinit=True, project_root=project_root)


@contextlib.contextmanager
def _serving(
    tmp_path: Path, replies: list[tuple[int, Any]], api_key: str | None = _TEST_KEY, config: str = ''
) -> Iterator[_Endpoint]:
    """An `_Endpoint` with `replies`, which the `specstream` client calls for the duration of the context."""
    endpoint = _Endpoint(replies)
    server = ThreadingHTTPServer(('127.0.0.1', 0), endpoint.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with _configure(tmp_path, api_key, config) as mp:
            mp.setattr(specstream, '_BASE_URL', f'http://127.0.0.1:{server.server_address[1]}')
            yield endpoint
    finally:
        server.shutdown()
        server.server_close()


def test_search(uses_db: None, tmp_path: Path) -> None:
    with _serving(tmp_path, [(200, {'data': _SEARCH_DATA})]) as endpoint:
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(
            results=specstream.search(t.query, num=5, include_domains=['pixeltable.com'], country='us')
        )
        validate_update_status(t.insert(query=_QUERY), 1)
        results = t.select(t.results).collect()['results'][0]

    assert len(endpoint.requests) == 1
    request = endpoint.requests[0]
    assert request['path'] == '/v1/web-search'
    assert request['headers']['Authorization'] == f'Bearer {_TEST_KEY}'
    # unset options are left to the service; speed defaults to fast
    assert request['body'] == {
        'q': _QUERY,
        'num': 5,
        'speed': 'fast',
        'country': 'us',
        'include_domains': ['pixeltable.com'],
    }
    assert results['request_id'] == 'req_search'
    assert results['sources'] == [_SEARCH_DATA['sources'][0]]


def test_search_without_sources(uses_db: None, tmp_path: Path) -> None:
    with _serving(tmp_path, [(200, {'data': {'request_id': 'req_empty', 'sources': None}})]):
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        validate_update_status(t.insert(query=_QUERY), 1)
        assert t.select(t.results).collect()['results'][0] == {'request_id': 'req_empty', 'sources': []}


def test_extract(uses_db: None, tmp_path: Path) -> None:
    failed_data = {
        'request_id': 'req_failed',
        'results': [{'url': _MISSING_URL, 'status': 'not_found', 'reason': 'HTTP 404', 'text': ''}],
    }
    with _serving(tmp_path, [(200, {'data': _EXTRACT_DATA}), (200, {'data': failed_data})]) as endpoint:
        t = pxt.create_table('test_tbl', {'id': pxt.Int, 'url': pxt.String | None})
        t.add_computed_column(page=specstream.extract(t.url, query='What is Pixeltable?', max_chars=4000))
        validate_update_status(t.insert([{'id': 0, 'url': _URL}]), 1)
        # a page the service could not read is a result with its status, not a row error
        validate_update_status(t.insert([{'id': 1, 'url': _MISSING_URL}]), 1)
        pages = t.order_by(t.id).select(t.page).collect()['page']

    request = endpoint.requests[0]
    assert request['path'] == '/v1/extract'
    assert request['headers']['Authorization'] == f'Bearer {_TEST_KEY}'
    assert request['body'] == {'urls': [_URL], 'query': 'What is Pixeltable?', 'max_chars': 4000}
    assert pages[0] == _EXTRACT_DATA
    assert pages[1]['results'][0]['status'] == 'not_found'
    assert pages[1]['results'][0]['reason'] == 'HTTP 404'


@pytest.mark.parametrize(
    ('status', 'error_code'),
    [
        (401, pxt.ErrorCode.PROVIDER_AUTH_ERROR),
        (402, pxt.ErrorCode.PROVIDER_AUTH_ERROR),
        (422, pxt.ErrorCode.PROVIDER_BAD_REQUEST),
    ],
)
def test_status_errors(uses_db: None, tmp_path: Path, status: int, error_code: pxt.ErrorCode) -> None:
    reply = {'error': {'code': 'some_code', 'message': f'The message for {status}.'}}
    with _serving(tmp_path, [(status, reply)]):
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        # the service's own message reaches the user
        with pxt_raises(error_code, match=f'HTTP {status}. The message for {status}.'):
            t.insert(query=_QUERY)


def test_status_error_without_body(uses_db: None, tmp_path: Path) -> None:
    with _serving(tmp_path, [(400, '')]):
        t = pxt.create_table('test_tbl', {'url': pxt.String | None})
        t.add_computed_column(page=specstream.extract(t.url))
        with pxt_raises(pxt.ErrorCode.PROVIDER_BAD_REQUEST, match='SpecStream returned HTTP 400.'):
            t.insert(url=_URL)


def test_auth_error_names_key(uses_db: None, tmp_path: Path) -> None:
    with _serving(tmp_path, [(401, {'error': {'code': 'unauthorized', 'message': 'Invalid API key.'}})]):
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        with pxt_raises(pxt.ErrorCode.PROVIDER_AUTH_ERROR, match='SPECSTREAM_API_KEY'):
            t.insert(query=_QUERY)


@pytest.mark.parametrize('body', [{'sources': []}, {'data': ['not', 'an', 'object']}, '[]'])
def test_unexpected_response(uses_db: None, tmp_path: Path, body: Any) -> None:
    # a success body without the `data` object every SpecStream response wraps its payload in
    with _serving(tmp_path, [(200, body)]):
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        with pxt_raises(pxt.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE, match='without a `data` object'):
            t.insert(query=_QUERY)


def test_rate_limit_is_retried(uses_db: None, tmp_path: Path) -> None:
    rate_limited = {'error': {'code': 'rate_limited', 'message': 'Slow down.'}}
    with _serving(tmp_path, [(429, rate_limited), (200, {'data': _SEARCH_DATA})]) as endpoint:
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        validate_update_status(t.insert(query=_QUERY), 1)
        assert len(endpoint.requests) == 2
        assert t.select(t.results).collect()['results'][0]['request_id'] == 'req_search'


def test_missing_key(uses_db: None, tmp_path: Path) -> None:
    with _serving(tmp_path, [(200, {'data': _SEARCH_DATA})], api_key=None) as endpoint:
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        with pxt_raises(pxt.ErrorCode.MISSING_CREDENTIALS, match='specstream'):
            t.insert(query=_QUERY)
        assert endpoint.requests == []


def test_config_file_key(uses_db: None, tmp_path: Path) -> None:
    config = '[specstream]\napi_key = "key-from-config"\n'
    with _serving(tmp_path, [(200, {'data': _SEARCH_DATA})], api_key=None, config=config) as endpoint:
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query))
        validate_update_status(t.insert(query=_QUERY), 1)
        assert endpoint.requests[0]['headers']['Authorization'] == 'Bearer key-from-config'


def test_tool_invocation(uses_db: None, tmp_path: Path) -> None:
    from pixeltable.functions.openai import invoke_tools

    # an OpenAI response calling the tool, in place of a model's, so that the test needs no LLM; the published schema
    # marks `speed` as required, so a model sends it
    arguments = json.dumps({'query': _QUERY, 'speed': 'fast'})
    response = {'choices': [{'message': {'tool_calls': [{'function': {'name': 'search', 'arguments': arguments}}]}}]}
    with _serving(tmp_path, [(200, {'data': _SEARCH_DATA})]) as endpoint:
        t = pxt.create_table('test_tbl', {'response': pxt.Json | None})
        t.add_computed_column(tool_calls=invoke_tools(pxt.tools(specstream.search), t.response))
        validate_update_status(t.insert(response=response), 1)
        tool_calls = t.select(t.tool_calls).collect()['tool_calls'][0]

    assert endpoint.requests[0]['body'] == {'q': _QUERY, 'speed': 'fast'}
    assert tool_calls['search'][0]['sources'][0]['url'] == _URL


@pytest.mark.expensive
@pytest.mark.skip_merge_queue
@rerun_on_network_error()
class TestSpecStream:
    def test_search_live(self, uses_db: None) -> None:
        skip_test_if_no_client('specstream')
        t = pxt.create_table('test_tbl', {'query': pxt.String | None})
        t.add_computed_column(results=specstream.search(t.query, num=3))

        validate_update_status(t.insert(query=_QUERY), 1)
        results = t.select(t.results).collect()['results'][0]
        assert 0 < len(results['sources']) <= 3
        assert all(source['url'].startswith('http') for source in results['sources'])

    def test_extract_live(self, uses_db: None) -> None:
        skip_test_if_no_client('specstream')
        t = pxt.create_table('test_tbl', {'url': pxt.String | None})
        t.add_computed_column(page=specstream.extract(t.url))

        validate_update_status(t.insert(url=_URL), 1)
        page = t.select(t.page).collect()['page'][0]
        assert page['results'][0]['status'] == 'ok'
        assert 'pixeltable' in page['results'][0]['text'].lower()
