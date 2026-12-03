"""
Pixeltable [UDFs](https://docs.pixeltable.com/platform/udfs-in-pixeltable) that wrap
[SpecStream](https://specstream.ai/)'s web search and page extraction APIs. In order to use them, the API key must be
specified either with the `SPECSTREAM_API_KEY` environment variable, or as `api_key` in the `specstream` section of the
Pixeltable config file.
"""

import json
from typing import Any, Literal, NotRequired, TypedDict, cast

import aiohttp

import pixeltable as pxt
from pixeltable import exceptions as excs
from pixeltable.env import register_client
from pixeltable.runtime import get_runtime
from pixeltable.utils.http import extract_retry_delay_from_headers

_BASE_URL = 'https://api.specstream.ai'
_REQUEST_TIMEOUT = 60.0
_USER_AGENT = f'Pixeltable/{pxt.__version__} (+https://github.com/pixeltable/pixeltable)'

# How a failed response maps onto Pixeltable's error codes. The code decides whether the scheduler retries the row.
_STATUS_ERROR_CODES: dict[int, excs.ErrorCode] = {
    400: excs.ErrorCode.PROVIDER_BAD_REQUEST,
    401: excs.ErrorCode.PROVIDER_AUTH_ERROR,
    402: excs.ErrorCode.PROVIDER_AUTH_ERROR,
    403: excs.ErrorCode.PROVIDER_AUTH_ERROR,
    404: excs.ErrorCode.PROVIDER_BAD_REQUEST,
    408: excs.ErrorCode.PROVIDER_TIMEOUT,
    422: excs.ErrorCode.PROVIDER_BAD_REQUEST,
    429: excs.ErrorCode.RATE_LIMITED,
    503: excs.ErrorCode.PROVIDER_OVERLOADED,
    504: excs.ErrorCode.PROVIDER_TIMEOUT,
}


def _error_message(body: str) -> str:
    """The `error.message` of a SpecStream error body, or the body itself if it has none."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body[:500]
    if isinstance(parsed, dict) and isinstance(parsed.get('error'), dict):
        message = parsed['error'].get('message')
        if isinstance(message, str) and len(message) > 0:
            return message
    return body[:500]


def _status_error(status: int, body: str = '', retry_after: float | None = None) -> excs.ExternalServiceError:
    message = f'SpecStream returned HTTP {status}.'
    detail = _error_message(body)
    if len(detail) > 0:
        message += f' {detail}'
    if status in (401, 403):
        message += '\nCheck SPECSTREAM_API_KEY, or `api_key` in the `specstream` configuration section.'
    return excs.ExternalServiceError(
        _STATUS_ERROR_CODES.get(status, excs.ErrorCode.PROVIDER_ERROR),
        message,
        provider='specstream',
        status_code=status,
        retry_after=retry_after,
    )


def _only_set(**fields: Any) -> dict[str, Any]:
    """The fields a caller gave a value, so that the service applies its own defaults to the rest."""
    return {name: value for name, value in fields.items() if value is not None}


class _SpecStreamClient:
    """Calls the SpecStream web search and extract REST APIs with the configured API key."""

    _request_headers: dict[str, str]
    _session: aiohttp.ClientSession | None

    def __init__(self, api_key: str):
        self._request_headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'User-Agent': _USER_AGENT,
        }
        self._session = None  # defer session creation until we have a running event loop

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession(base_url=_BASE_URL)
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def post(self, endpoint: str, request: dict[str, Any]) -> dict[str, Any]:
        """The `data` object of the endpoint's response; every SpecStream success body wraps its payload in one."""
        async with self._get_session().post(
            endpoint, json=request, headers=self._request_headers, timeout=aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT)
        ) as resp:
            if resp.status != 200:
                raise _status_error(resp.status, await resp.text(), extract_retry_delay_from_headers(resp.headers))
            body = await resp.json(content_type=None)
            data = body.get('data') if isinstance(body, dict) else None
            if not isinstance(data, dict):
                raise excs.ExternalServiceError(
                    excs.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE,
                    f'SpecStream {endpoint} returned a response without a `data` object.',
                    provider='specstream',
                )
            return data


@register_client('specstream', credential_param='api_key')
def _(api_key: str) -> _SpecStreamClient:
    return _SpecStreamClient(api_key)


def _client() -> _SpecStreamClient:
    return get_runtime().get_client('specstream')


class SpecStreamSource(TypedDict):
    url: str
    title: NotRequired[str | None]
    snippet: NotRequired[str | None]
    site: NotRequired[str | None]
    published: NotRequired[str | None]
    highlights: NotRequired[list[str] | None]
    excerpt: NotRequired[str | None]


class SpecStreamSearchResponse(TypedDict):
    request_id: str
    query: NotRequired[str]
    took_ms: NotRequired[int]
    price_usd: NotRequired[float]
    sources: list[SpecStreamSource]


@pxt.udf(is_deterministic=False, resource_pool='request-rate:specstream')
async def search(
    query: str,
    *,
    num: int | None = None,
    speed: Literal['fast', 'default'] = 'fast',
    page: int | None = None,
    news: bool | None = None,
    language: str | None = None,
    country: str | None = None,
    safe: Literal['off', 'moderate', 'strict'] | None = None,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    source_max_chars: int | None = None,
) -> SpecStreamSearchResponse:
    """Search the web and return source URLs, titles and snippets.

    Equivalent to the SpecStream web search API endpoint.
    For additional details, see: <https://specstream.ai/docs>

    Request throttling:
    Applies the rate limit set in the config (section `specstream`, key `rate_limit`). If no rate
    limit is configured, uses a default of 600 RPM.

    Args:
        query: The search query, up to 2000 characters.
        num: How many sources to return, from 1 to 200. Defaults to the service's setting.
        speed: How much work the service puts into the search. `default` searches more thoroughly and costs five
            times `fast`.
        page: The page of results to return, from 1 to 10.
        news: Search news sources only.
        language: A two-letter language code that the sources should be written in.
        country: A two-letter country code to localize the results to.
        safe: The safe search level.
        include_domains: Return sources from these domains only; up to 20.
        exclude_domains: Never return sources from these domains; up to 20.
        source_max_chars: Return each source's page text in `excerpt`, cut to this many characters, from 1 to
            10000.

    Returns:
        A dictionary with the following entries:

        - `request_id` (`str`): SpecStream's ID for this search, for support requests
        - `query` (`str`): the query, as the service ran it
        - `took_ms` (`int`): how long the search took
        - `price_usd` (`float`): what the search cost
        - `sources` (`list`): the sources, ordered by decreasing relevance, each with

            - `url` (`str`): the source URL
            - `title` (`str | None`): the page title
            - `snippet` (`str | None`): a passage of the page that matches `query`
            - `site` (`str | None`): the site's domain
            - `published` (`str | None`): the publication date, as `YYYY-MM-DD`, if known
            - `highlights` (`list[str] | None`): further matching passages
            - `excerpt` (`str | None`): the page text, if `source_max_chars` asked for it

    Examples:
        Search for each row's question:

        >>> from pixeltable.functions import specstream
        >>> tbl.add_computed_column(results=specstream.search(tbl.question, num=5))

        Read the first source's URL and snippet out of the response:

        >>> tbl.select(
        ...     tbl.results.sources[0].url, tbl.results.sources[0].snippet
        ... ).collect()

        Search news from a list of sites only:

        >>> tbl.add_computed_column(
        ...     news=specstream.search(
        ...         tbl.topic,
        ...         news=True,
        ...         include_domains=['reuters.com', 'apnews.com'],
        ...     )
        ... )

        Make search available to an LLM using the existing tool-calling API:

        >>> tools = pxt.tools(specstream.search)
    """
    request = _only_set(
        q=query,
        num=num,
        speed=speed,
        page=page,
        news=news,
        language=language,
        country=country,
        safe=safe,
        include_domains=include_domains,
        exclude_domains=exclude_domains,
        source_max_chars=source_max_chars,
    )
    data = await _client().post('/v1/web-search', request)
    sources = data.get('sources')
    # a source without a URL is not one a caller can cite or extract
    if not isinstance(sources, list):
        sources = []
    data['sources'] = [source for source in sources if isinstance(source, dict) and source.get('url')]
    return cast(SpecStreamSearchResponse, data)


class SpecStreamPage(TypedDict):
    url: str
    status: str
    reason: NotRequired[str | None]
    title: NotRequired[str | None]
    text: NotRequired[str | None]
    text_truncated: NotRequired[bool | None]
    published: NotRequired[str | None]
    final_url: NotRequired[str | None]


class SpecStreamExtractResponse(TypedDict):
    request_id: str
    took_ms: NotRequired[int]
    price_usd: NotRequired[float]
    results: list[SpecStreamPage]


@pxt.udf(is_deterministic=False, resource_pool='request-rate:specstream')
async def extract(
    url: str,
    *,
    format: Literal['markdown', 'text', 'html'] | None = None,
    query: str | None = None,
    max_chars: int | None = None,
) -> SpecStreamExtractResponse:
    """Read a web page and return its text.

    Equivalent to the SpecStream extract API endpoint.
    For additional details, see: <https://specstream.ai/docs>

    Request throttling:
    Applies the rate limit set in the config (section `specstream`, key `rate_limit`). If no rate
    limit is configured, uses a default of 600 RPM.

    Args:
        url: An HTTP or HTTPS page URL.
        format: The format of the returned text: `markdown`, `text` or `html`. Defaults to the service's setting,
            which is `markdown`.
        query: Return only the passages of the page that match this query, rather than the whole page.
        max_chars: The most characters of text to return, from 100 to 100000.

    Returns:
        A dictionary with the following entries:

        - `request_id` (`str`): SpecStream's ID for this request, for support requests
        - `took_ms` (`int`): how long the request took
        - `price_usd` (`float`): what the request cost
        - `results` (`list`): one entry for `url`, with

            - `url` (`str`): the page URL
            - `status` (`str`): `ok` if the page was read; otherwise `blocked`, `not_found`, `empty`,
                `unsupported`, `invalid_url` or `failed`
            - `reason` (`str | None`): why the page could not be read, if `status` is not `ok`
            - `title` (`str | None`): the page title
            - `text` (`str | None`): the page text, in `format`; empty if the page could not be read
            - `text_truncated` (`bool | None`): whether `text` was cut to `max_chars`
            - `published` (`str | None`): the publication date, if known
            - `final_url` (`str | None`): the URL after redirects

        A page that could not be read is reported through `status` rather than as a UDF error.

    Examples:
        Extract the text of a column of page URLs:

        >>> from pixeltable.functions import specstream
        >>> tbl.add_computed_column(page=specstream.extract(tbl.url))

        Read the text, and whether the page could be read, out of the response:

        >>> tbl.select(tbl.page.results[0].status, tbl.page.results[0].text).collect()

        Keep only the passages that answer each row's question:

        >>> tbl.add_computed_column(
        ...     page=specstream.extract(tbl.url, query=tbl.question, max_chars=4000)
        ... )
    """
    request = _only_set(urls=[url], format=format, query=query, max_chars=max_chars)
    return cast(SpecStreamExtractResponse, await _client().post('/v1/extract', request))


__all__ = ['extract', 'search']


def __dir__() -> list[str]:
    return __all__
