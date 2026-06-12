"""Report exporter — turns a finished crawl into two artifacts (plan §9).

  - report.json : the machine-readable, lossless snapshot (EndpointStore.export()
    plus the run metadata). This is the canonical output.
  - report.md   : a human-readable digest. A header (target / scope / mode /
    timestamp / LLM usage) followed by tables: API endpoints grouped by category,
    UI routes, forms (with side-effect + submitted/skip), and the action audit
    trail.

The reporter is deliberately dumb: it only *reads* the plain-dict shape produced
by ``EndpointStore.export()`` — it never imports the live models — so it can run
against a serialized snapshot just as well as a live store. ``write_reports`` is
the one entry point that does touch the live ``store``/``config`` objects, purely
to build the dicts the other two functions consume.
"""

from __future__ import annotations

import json
from collections import defaultdict


def export_json(store_export: dict, meta: dict, path: str) -> None:
    """Write the lossless JSON report to ``path``.

    The file is a single object: ``{"meta": ..., **store_export}``. ``meta``
    carries run-level facts (target / scope / mode / timestamp / llm usage); the
    store export carries the discovered data. Sets have already been turned into
    sorted lists by ``EndpointStore.export()``, so this is plain ``json.dump``.
    """
    payload = {"meta": meta, **store_export}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=False)


# --- Markdown helpers --------------------------------------------------------


def _md_escape(value: object) -> str:
    """Make a cell value safe to drop into a Markdown table.

    Pipes break table columns and newlines break rows, so neutralize both. None
    becomes an empty cell. Everything else is stringified first.
    """
    if value is None:
        return ""
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _fmt_list(value: object, sep: str = ", ") -> str:
    """Render a list/tuple value as a compact joined string for one table cell."""
    if isinstance(value, list | tuple):
        return sep.join(_md_escape(v) for v in value)
    return _md_escape(value)


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Build a GitHub-flavored Markdown table as a list of lines.

    Cells are assumed to be pre-escaped strings. An empty ``rows`` yields a
    single italic "_none_" line instead of a header-only table so the section
    still reads cleanly.
    """
    if not rows:
        return ["_none_", ""]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")  # trailing blank line so the next section separates cleanly
    return lines


def export_markdown(store_export: dict, meta: dict, path: str) -> None:
    """Write the human-readable Markdown report to ``path``.

    Layout (plan §9): a header block, then API endpoints grouped by category
    (``None`` -> "uncategorized"), a routes table, a forms table, and finally the
    actions/audit table. Reads only the plain-dict shapes from the store export.
    """
    lines: list[str] = []

    # ---- header -------------------------------------------------------------
    lines.append("# Recon Report")
    lines.append("")
    lines.append(f"- **Target:** {_md_escape(meta.get('target'))}")
    # scope may be a list of hosts, a single string, or absent.
    lines.append(f"- **Scope:** {_fmt_list(meta.get('scope'))}")
    lines.append(f"- **Mode:** {_md_escape(meta.get('mode'))}")
    lines.append(f"- **Status:** {_md_escape(meta.get('run_status', 'completed'))}")
    if meta.get("current_phase"):
        lines.append(f"- **Current phase:** {_md_escape(meta.get('current_phase'))}")
    if meta.get("output_dir"):
        lines.append(f"- **Output dir:** {_md_escape(meta.get('output_dir'))}")
    if meta.get("log_path"):
        lines.append(f"- **Log:** {_md_escape(meta.get('log_path'))}")
    if meta.get("queue_log_path"):
        lines.append(f"- **Queue log:** {_md_escape(meta.get('queue_log_path'))}")
    if meta.get("error_type") or meta.get("error"):
        lines.append(
            "- **Error:** "
            f"{_md_escape(meta.get('error_type'))}: {_md_escape(meta.get('error'))}"
        )
    lines.append(f"- **Timestamp:** {_md_escape(meta.get('timestamp'))}")
    lines.append(
        "- **LLM usage:** "
        f"{_md_escape(meta.get('llm_calls', 0))} calls, "
        f"{_md_escape(meta.get('llm_tokens', 0))} tokens"
    )

    # A short counts summary straight from the store's own stats (if present).
    stats = store_export.get("stats", {})
    if stats:
        lines.append(
            "- **Discovered:** "
            f"{_md_escape(stats.get('api_count', 0))} API endpoints, "
            f"{_md_escape(stats.get('route_count', 0))} routes, "
            f"{_md_escape(stats.get('form_count', 0))} forms, "
            f"{_md_escape(stats.get('action_count', 0))} actions"
        )
    lines.append("")

    # ---- API endpoints, grouped by category ---------------------------------
    lines.append("## API Endpoints")
    lines.append("")
    api_endpoints = store_export.get("api_endpoints", [])

    # Group by category; None (not yet classified) -> "uncategorized".
    grouped: dict[str, list[dict]] = defaultdict(list)
    for ep in api_endpoints:
        category = ep.get("category") or "uncategorized"
        grouped[category].append(ep)

    if not api_endpoints:
        lines.extend(["_none_", ""])
    else:
        api_headers = ["Method", "Template", "Side Effect", "Status Codes", "Source", "Params"]
        # Stable, readable order: alphabetical, but keep "uncategorized" last.
        def _category_sort_key(name: str) -> tuple[int, str]:
            return (1 if name == "uncategorized" else 0, name)

        for category in sorted(grouped, key=_category_sort_key):
            eps = grouped[category]
            lines.append(f"### {_md_escape(category)} ({len(eps)})")
            lines.append("")
            rows = []
            for ep in eps:
                side_effect = ep.get("side_effect") or ""
                if ep.get("method_confidence") == "inferred":
                    side_effect = f"{side_effect}?" if side_effect else "?"
                rows.append(
                    [
                        _md_escape(ep.get("method")),
                        _md_escape(ep.get("url_template")),
                        _md_escape(side_effect),
                        _fmt_list(ep.get("status_codes")),
                        _md_escape(ep.get("source")),
                        _fmt_list(ep.get("param_names")),
                    ]
                )
            lines.extend(_md_table(api_headers, rows))

    # ---- UI routes ----------------------------------------------------------
    lines.append("## Routes")
    lines.append("")
    route_headers = ["Path", "Template", "Discovered Via", "Triggers"]
    route_rows = [
        [
            _md_escape(r.get("path")),
            _md_escape(r.get("template")),
            _md_escape(r.get("discovered_via")),
            _fmt_list(r.get("triggers")),
        ]
        for r in store_export.get("routes", [])
    ]
    lines.extend(_md_table(route_headers, route_rows))

    # ---- Forms --------------------------------------------------------------
    lines.append("## Forms")
    lines.append("")
    form_headers = [
        "Action",
        "Method",
        "Category",
        "Side Effect",
        "Auth",
        "File",
        "Submitted",
        "Skip Reason",
        "Filled By",
    ]
    form_rows = [
        [
            _md_escape(f.get("action")),
            _md_escape(f.get("method")),
            _md_escape(f.get("category")),
            _md_escape(f.get("side_effect")),
            _md_escape(f.get("auth_required")),
            _md_escape(f.get("accepts_file")),
            _md_escape(f.get("submitted")),
            _md_escape(f.get("skip_reason")),
            _md_escape(f.get("filled_by")),
        ]
        for f in store_export.get("forms", [])
    ]
    lines.extend(_md_table(form_headers, form_rows))

    # ---- Actions / audit trail ----------------------------------------------
    lines.append("## Actions (Audit Trail)")
    lines.append("")
    action_headers = ["Kind", "Target", "Detail", "Performed", "Reason"]
    action_rows = [
        [
            _md_escape(a.get("kind")),
            _md_escape(a.get("target")),
            _md_escape(a.get("detail")),
            _md_escape(a.get("performed")),
            _md_escape(a.get("reason")),
        ]
        for a in store_export.get("actions", [])
    ]
    lines.extend(_md_table(action_headers, action_rows))

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")


def write_reports(store, config, meta: dict, out_dir: str) -> tuple[str, str]:
    """Write both ``report.json`` and ``report.md`` into ``out_dir``.

    ``store`` is a live ``EndpointStore`` and ``config`` a ``ReconConfig``; this
    is the only function that touches them. We snapshot the store via
    ``store.export()`` and enrich the caller-supplied ``meta`` with a few facts
    derived from ``config`` (target / scope / mode) when they are not already
    present, so callers can pass a minimal meta. Returns ``(json_path, md_path)``.
    """
    import os

    os.makedirs(out_dir, exist_ok=True)

    store_export = store.export()

    # Enrich meta from config without clobbering anything the caller set. Read
    # config defensively (getattr) so a partially-built/mock config still works.
    enriched = dict(meta)
    enriched.setdefault("target", getattr(config, "target_url", None))

    scope = getattr(config, "scope", None)
    if "scope" not in enriched and scope is not None:
        enriched["scope"] = list(getattr(scope, "hosts", []) or [])

    if "mode" not in enriched:
        safety = getattr(config, "safety", None)
        safe_mode = bool(getattr(safety, "safe_mode", False)) if safety else False
        enriched["mode"] = "safe" if safe_mode else "aggressive"

    json_path = os.path.join(out_dir, "report.json")
    md_path = os.path.join(out_dir, "report.md")

    export_json(store_export, enriched, json_path)
    export_markdown(store_export, enriched, md_path)

    return json_path, md_path
