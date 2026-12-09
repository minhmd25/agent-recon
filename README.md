# Recon Agent

Recon Agent is a Python CLI that uses Playwright to map public pages and APIs in a web app. It follows SPA routes, records the requests each page makes, and combines that evidence with endpoint references found in JavaScript, the DOM, and API documentation.

## What it collects

- **Browser traffic:** HTTP methods, status codes, content types, parameter names, and GraphQL operation names.
- **Routes and forms:** SPA navigation, links, a route-to-request graph, and form metadata. The crawler runs anonymously and does not fill or submit forms.
- **Endpoint inventory:** Groups URLs such as `/users/42` and `/users/99` under `/users/{id}`. Reports distinguish observed traffic and OpenAPI declarations from unverified candidates.

## Run the local demo

From the repository root, set up Python 3.10+ and Chromium:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m playwright install chromium
```

Start the bundled SPA and mock API:

```bash
python -m tests.fixtures.server
```

In a second terminal, activate `.venv` and run:

```bash
recon-agent --config config.yaml
```

The CLI prints paths to `report.json` and `report.md` under `recon_output/`. In the demo, look for the observed request `GET /api/v1/dashboard/stats`, the OpenAPI declaration `GET /api/spec-only/{id}`, and the unverified JavaScript candidate `/api/lazy/declared`.

## Inventory your app

```bash
recon-agent --url https://app.example.test/ --max-pages 50
```

Use [`config.example.yaml`](config.example.yaml) to set host scope, crawl limits, and known OpenAPI or sitemap paths. The default run respects `robots.txt` for configured origins and needs no credentials or LLM. `--llm` enables optional enrichment. Run only against apps you own or have permission to assess.

## Tests

```bash
pytest -q
ruff check .
```

[`tests/test_e2e.py`](tests/test_e2e.py) verifies collection against the local SPA in Chromium, including that forms are recorded without submission.
