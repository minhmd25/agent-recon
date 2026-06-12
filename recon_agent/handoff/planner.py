"""Workplan adapter (plan KE_HOACH §B.5–B.7) — deterministic, 0 token by default.

Maps each OWASP-WSTG item to its candidate targets by evaluating a declarative
rule (from wstg_map.yaml) against the catalog facets. This is the "inverted"
selection: per check we pull only the matching subset, instead of scanning every
endpoint for every check.

Rule shape (per WSTG id):
    scope:   host | surface | endpoint | flow   # which tier (informational)
    source:  endpoints | forms                  # what to select over (default endpoints)
    where:   "<predicate over facets>"          # omit for host scope
    cap_per: equiv_class                         # optional: 1 representative per class
    priority_categories: [..]                    # optional: sort these first
    note:    "human label"                       # optional

`where` is evaluated by a *restricted* AST interpreter (names + boolean ops +
comparisons + literals/lists only — no calls, no attribute access), so the YAML
stays data, never code. The facet names available are the endpoint/form fields
plus `mutating` and the target-level `cookie_auth`.

The mapping is OWASP-aware; the recon facets it reads are not — swapping the
taxonomy means editing wstg_map.yaml only, never the recon (KE_HOACH §B.1).
"""

from __future__ import annotations

import ast
import os

from ..logsetup import get_logger

log = get_logger(__name__)

_DEFAULT_MAP = os.path.join(os.path.dirname(__file__), "wstg_map.yaml")
# Cap per check so one rule can't enqueue thousands of targets on a huge app.
_DEFAULT_CAP = 50


# ---- safe predicate evaluation ----------------------------------------------

_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
    ast.Compare, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
    ast.Name, ast.Load, ast.Constant,
    ast.List, ast.Tuple, ast.Set,
)


def _eval_predicate(expr: str, env: dict) -> bool:
    """Evaluate a restricted boolean expression against `env`. Falsey on error."""
    if not expr:
        return True
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        log.warning("workplan: bad predicate %r", expr)
        return False
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            log.warning("workplan: disallowed token %s in %r", type(node).__name__, expr)
            return False
    try:
        return bool(_eval_node(tree.body, env))
    except Exception as exc:
        log.debug("workplan: predicate eval failed (%s): %r", type(exc).__name__, expr)
        return False


def _eval_node(node, env: dict):
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, env) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_node(node.operand, env)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators, strict=False):
            right = _eval_node(comp, env)
            if isinstance(op, ast.Eq) and not (left == right):
                return False
            if isinstance(op, ast.NotEq) and not (left != right):
                return False
            if isinstance(op, ast.In) and left not in right:
                return False
            if isinstance(op, ast.NotIn) and left in right:
                return False
            left = right
        return True
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return [_eval_node(e, env) for e in node.elts]
    raise ValueError(f"unsupported node {type(node).__name__}")


# ---- rule loading + workplan building ---------------------------------------


def load_rules(path: str | None = None) -> dict:
    """Load the WSTG mapping YAML. Returns {} if missing/unreadable."""
    import yaml

    path = path or _DEFAULT_MAP
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except OSError:
        log.warning("workplan: could not read rule map %s", path)
        return {}
    return data if isinstance(data, dict) else {}


def _facet_env(item: dict, cookie_auth: bool) -> dict:
    """Build the predicate environment for one endpoint/form."""
    env = dict(item)
    env["mutating"] = item.get("side_effect") == "mutating"
    env["cookie_auth"] = cookie_auth
    return env


def _priority(item: dict, priority_categories: list[str]) -> tuple:
    """Sort key deciding who survives the per-check cap (lower = kept first).

    Order of preference:
      1. Confirmed over phantom — a route_fragment (a JS-scraped ``/delete`` we
         never saw on the wire) ranks LAST, so cap slots go to real endpoints
         instead of being eaten by unverified client-router fragments.
      2. Observed method over inferred — an endpoint we actually saw beats one
         whose verb we only guessed.
      3. Then the rule's prioritized categories, then auth-gated, then has-params.
    """
    cat = item.get("category") or ""
    is_fragment = 1 if item.get("route_fragment") else 0
    inferred = 1 if item.get("method_confidence") == "inferred" else 0
    in_priority = 0 if cat in (priority_categories or []) else 1
    return (is_fragment, inferred, in_priority,
            0 if item.get("auth_required") else 1,
            0 if item.get("has_path_params") else 1)


def build_workplan(catalog, rules: dict, cap: int = _DEFAULT_CAP) -> dict:
    """Produce {wstg_id: {scope, source, note, targets:[...]}} from catalog+rules.

    `catalog` is a ReconCatalog. Each endpoint/form is matched against the rule's
    `where` predicate; matches are ranked, capped, and (optionally) reduced to one
    representative per equiv_class.
    """
    from .catalog import ReconCatalog  # local import to avoid a cycle at import time

    assert isinstance(catalog, ReconCatalog)
    endpoints = catalog.search()  # all, unfiltered
    forms = catalog.forms()
    cookie_auth = bool(catalog.target_profile().get("cookies") or [])

    plan: dict = {}
    for wstg_id, rule in rules.items():
        if not isinstance(rule, dict):
            continue
        scope = str(rule.get("scope", "endpoint"))
        note = str(rule.get("note", ""))

        if scope == "host":
            plan[wstg_id] = {
                "scope": scope,
                "source": "host",
                "note": note,
                "targets": [{"key": "HOST", "reason": "target-level check"}],
            }
            continue

        source = str(rule.get("source", "endpoints"))
        items = forms if source == "forms" else endpoints
        where = rule.get("where") or ""
        priority_categories = rule.get("priority_categories") or []
        cap_per = rule.get("cap_per")

        matched = [it for it in items if _eval_predicate(where, _facet_env(it, cookie_auth))]
        if source != "forms":
            matched.sort(key=lambda it: _priority(it, priority_categories))

        targets: list[dict] = []
        seen_classes: set[str] = set()
        for it in matched:
            if cap_per == "equiv_class" and source != "forms":
                cls = it.get("equiv_class") or ""
                if cls in seen_classes:
                    continue
                seen_classes.add(cls)
            key = it.get("key") or it.get("action") or it.get("ui_selector") or ""
            targets.append({
                "key": key,
                "category": it.get("category"),
                "reason": where or note or scope,
            })
            if len(targets) >= cap:
                log.info("workplan: %s capped at %d candidates", wstg_id, cap)
                break

        plan[wstg_id] = {"scope": scope, "source": source, "note": note, "targets": targets}

    return plan
