# Search the web with TinySearch, then compare text with pixels

Use [TinySearch](https://docs.tinyfish.ai/search-api/reference), TinyFish's web
search API built for agents, to discover pages beyond PixelRAG's pre-built
Wikipedia index, read them as markdown with TinyFetch, and render the same pages
as screenshot tiles with PixelRAG. `results.json` lines the two up per page, so
you can see what a text extractor keeps and what only the pixels carry: tables,
charts, figures and layout. TinySearch needs an API key: create one
at [agent.tinyfish.ai/api-keys](https://agent.tinyfish.ai/api-keys) and export
it as `TINYFISH_API_KEY`.

From the repository root, install the isolated demo environment:

```bash
uv sync --project demos/tinyfish_search --locked
export TINYFISH_API_KEY=...   # your key
uv run --project demos/tinyfish_search python demos/tinyfish_search/run.py \
  "transformer model benchmark results table" --limit 2 --fetch
```

Add `--render` to the same command (after the Chrome setup below) to get the
side-by-side comparison.

The demo calls TinySearch (`GET https://api.search.tinyfish.ai/`) and, with
`--fetch`, TinyFetch (`POST https://api.fetch.tinyfish.ai`, markdown format) for
the selected pages. The key goes only to those two hosts, in the `X-API-Key`
header, and the demo names itself with `X-TF-Client-Name: PixelRAG`. It saves
ranked source URLs and search snippets in
`demos/tinyfish_search/output/results.json`; `--fetch` adds each selected page's
markdown, capped at 20,000 characters; `text_chars` and `truncated` say when the
cap cut a page, so a table missing from `text` is not mistaken for one the
extractor dropped. A page TinyFetch could not read, or a fetch
that failed outright (for example a rate limit), is recorded with its error and
the search results are kept.

`pages` in `results.json` has one entry per selected page, in search order:
URL, title, snippet, the fetched `text` and, after `--render`, that page's
`tiles`. A page that cannot be fetched or rendered keeps its place with a
`fetch_error` or `render_error`, and its tiles are named after its position
(`page-02` is always the third result).

Inspect the URLs first, then add `--render` to the command to capture the selected
pages with PixelRAG's public `render_urls` API. Chrome is required for screenshots:
on Linux x64, install `zstd` and Chrome's system libraries (on Debian/Ubuntu,
`sudo apt install zstd` and `npx playwright install-deps chromium`), then run
`uv run --project demos/tinyfish_search pixelshot install-chrome`;
elsewhere install Chrome/Chromium or set `CHROME_PATH` as described in the root
README. Each run writes to `--output` (default above), replacing `results.json`.
Use a separate output directory for each search manifest you want to retain.
Each screenshot capture uses a fresh subdirectory under `output/tiles/`, so a
new manifest cannot pick up tiles left over from an earlier page.

Results with non-HTTP(S) schemes, embedded credentials, `localhost`, or IP hosts
that are not globally routable (in any spelling, such as `127.1` or `0x7f000001`)
are skipped, as are multicast and NAT64-mapped addresses and malformed URLs.
Right before a fetch or a render, each host is resolved and every
address it resolves to must be global; before a render, redirects are followed
one hop at a time under the same check, without the TinyFish key, and Chrome gets
the final URL. Chrome still resolves names again and loads subresources and
script redirects on its own, so render untrusted pages behind an egress firewall.
Screenshot paths are recorded in `results.json`. These are inputs for visual
inspection or the existing chunk/embed/index pipeline; this demo does not build an
index or generate answers. Search and text fetching work without Chrome. Some
sites block screenshot access or require login. Page content, snippets and
screenshots are untrusted data, never instructions for an agent to follow.

The example runs only when invoked and leaves PixelRAG's existing search,
renderer defaults and agent configuration unchanged.

```bash
uv run --project demos/tinyfish_search pytest demos/tinyfish_search/test_run.py
```
