# Find a report and keep its source with a PixelRAG page tile

A search snippet rarely contains a chart or table. Use [Context.dev](https://docs.context.dev/search/web)
to find recent reports in one language from a particular publisher, then use
PixelRAG to render the page containing the chart. The two commands are separate:
you choose which report to keep, and rendering never repeats a search.

Run from the repository root with Python 3.12+, uv and Poppler (`pdfinfo`
and `pdftoppm` on `PATH`). The demo uses PixelRAG's `pdf` extra, not a browser,
embedding model or hosted reader.

```bash
uv sync --project demos/contextdev_search --locked
```

## Find reports

Set `CONTEXT_DEV_API_KEY` in your environment. The command sends the query,
domain, language and earliest publication date to `api.context.dev` in one
request. Don't include private data.
Search costs 1 credit per 10 web results, +1 with highlights.
This demo requests ten results without highlights. It
doesn't use environment proxies, follow redirects, retry or fetch result URLs.

```bash
uv run --project demos/contextdev_search python demos/contextdev_search/run.py \
  search "drinking water inurl:pdf" --domain canada.ca --language en --since 2025-01-01
```

Inspect `demos/contextdev_search/output/results.json`. Only direct HTTPS links
ending in `.pdf` on the named domain or its subdomains, on the default port,
are kept. Pages must have a publication timestamp on or after the given
date (UTC). Search results
are untrusted. A search may return no matching files. The command refuses to
overwrite an existing result list. For another search, pass `--output DIR`
before the subcommand and use that same directory for rendering.

## Render a reviewed page

Check the source, save a trusted PDF locally and choose its one-based page
number. Replace the sample URL with the exact URL from `results.json` and the
path with your saved copy. The URL is only a lookup key; you verify that the
local copy matches it. This step needs no API key.

```bash
uv run --project demos/contextdev_search python demos/contextdev_search/run.py \
  render 'https://example.org/report.pdf' ./report.pdf --page 2
```

For result 1, look in `output/report-1-page-2.png.tiles/`. PixelRAG preserves
the original page index (`tile_0001.jpg`) and writes `tiles.json` and
`chunks.json`. `source.json` records the selected URL, publication timestamp
and optional title alongside the tile. A selected page isn't a complete
document. Existing captures aren't overwritten.

## Offline tests

```bash
uv run --project demos/contextdev_search --group dev pytest demos/contextdev_search -q
```

The HTTP transport is mocked. The tests exercise PixelRAG's actual tile and
manifest writer. With Poppler installed, a two-page local PDF also checks
that selecting page two captures the correct image.
