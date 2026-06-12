"""UC5 — Endpoint classifier.

Takes the deduped `ApiEndpoint` list and asks the model to assign a coarse,
DOMAIN-NEUTRAL resource category to each (auth / admin / user / content / file /
integration / config / static) so the report groups meaningfully on ANY target,
not just one product. The category is a technical-ROLE label, kept orthogonal to
side_effect (a create/delete endpoint keeps its resource category; the mutation
signal lives on side_effect). Endpoints are compacted to a single line each —
`METHOD path params=[...]` — and sent in batches so a large surface costs only a
handful of calls (plan §6.6 UC5).

Each endpoint is given a short integer index (its position in the batch) and the
model echoes that index, NOT the full key. Echoing long URL keys verbatim was a
real bug: 30+ keys overflowed the output-token ceiling (stop_reason=max_tokens)
before a single classification completed, yielding an empty result. A 1-2 digit
index is cheap to echo and we map it back to the exact endpoint locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from ..store.models import ApiEndpoint
from ..store.normalize import is_static_asset
from .client import LLMClient

# Largest number of endpoints to describe in one structured call. Kept small so
# the echoed {index, category} array comfortably fits max_tokens_per_call: at 30
# a pretty-printed reply overflowed 1024 tokens and came back truncated (invalid
# JSON → 0 mapped). 12 entries leave generous headroom even if the model is
# verbose; the salvage path in client._parse_json_object is the backstop.
_BATCH_SIZE = 12


@dataclass
class ClassificationStats:
    rule_categorized: int = 0
    llm_attempted: int = 0
    llm_mapped: int = 0
    llm_failures: int = 0


# Closed, DOMAIN-NEUTRAL category vocabulary — a technical ROLE label that holds
# on any web app (LMS, banking, SaaS, API-only), kept orthogonal to side_effect.
# Category answers "what kind of thing does this endpoint expose", NOT "what does
# it do to state" (that is side_effect: idempotent|mutating). So verb hints
# (create/delete/...) never pick a category here; they steer side_effect in
# store.facets. The 8 labels:
#
#   auth        login/logout/token/session/oauth — the credential surface
#   admin       privileged config / roles / permissions / site administration
#   user        a normal user's own profile/account/settings data
#   content     the app's core domain resources (courses, posts, orders, records,
#               reports, search results) — the deliberate catch-all noun bucket
#   file        upload/download/file handling
#   integration machine surface: graphql / rpc / webhook / 3rd-party / chatbot API
#   config      app/server settings, install, feature config, metadata probes
#   static      assets / JS / CSS / media
#   (None)      genuinely unknown → the LLM/agent decides
#
# Ordering = most-specific-role-first. auth before admin/user (a login may sit
# under /user); file/integration before the broad `content` bucket; static and
# the structural fallbacks last.
def rule_category(ep: ApiEndpoint) -> str | None:
    """Cheap deterministic, DOMAIN-AGNOSTIC resource category for an endpoint.

    Returns one of (auth/admin/user/content/file/integration/config/static) or
    None when nothing matches (the LLM classifier, if enabled, fills the rest).
    Designed to label any web app, not one product — see the vocabulary comment.
    """
    return category_for_url(ep.url_template, ep.param_names)


def category_for_url(url: str, param_names: tuple[str, ...] = ()) -> str | None:
    """URL-based core of the neutral classifier, shared by endpoints AND forms.

    A form is just an endpoint addressed by its `action` URL, so the same rules
    apply — this lets store.facets.enrich_form tag a form's category without
    duplicating the taxonomy.
    """
    parsed = urlparse(url)
    path = parsed.path.lower()
    last = path.rsplit("/", 1)[-1]          # last segment, for extension checks
    segs = [s for s in path.split("/") if s]
    # query+params are weak hints — used only for a few unambiguous tokens, never
    # for verbs (those drive side_effect, not category).
    qp = " ".join([parsed.query, " ".join(param_names)]).lower()

    # 0. static by EXTENSION wins over any path word: a .png/.css/.js is an asset
    #    even under /uploads/ or /admin/. Path-pattern static markers come later.
    if is_static_asset(url):
        return "static"

    # 1. auth — the credential/session surface
    if any(x in path for x in ("/login", "/logout", "/signin", "/sign-in",
                               "/signup", "/sign-up", "/oauth", "/openid",
                               "/sso", "/saml", "/token", "/session", "/auth")) \
            or "logintoken" in qp:
        return "auth"

    # 2. admin — privileged administration / access control
    if any(x in path for x in ("/admin", "/administrator", "/wp-admin", "/manage",
                               "/role", "/permission", "/capabilit", "/acl",
                               "/mfa", "/webservice", "/superuser", "/console")):
        return "admin"

    # 3. user — the caller's own profile/account (NOT arbitrary user resources,
    #    which are `content`; this is the "my account" surface)
    if any(x in path for x in ("/profile", "/account", "/me/", "/myaccount",
                               "/preferences", "/settings/profile", "user_picker",
                               "register_account")) \
            or path.rstrip("/").endswith(("/me", "/user", "/users/me")):
        return "user"

    # 4. file — upload/download/file handling
    if any(x in path for x in ("upload", "download", "draftfile", "pluginfile",
                               "/files", "/file", "filemanager", "attachment",
                               "/blob", "/document")) \
            or any(t in qp for t in ("filename", "filepath", "attachment")):
        return "file"

    # 5. integration — machine/automation surface (not "any /api path": a REST
    #    resource like /api/users/{id} should still be `user`/`content`). Reserve
    #    this for protocol/automation endpoints.
    if any(x in path for x in ("/graphql", "/jsonrpc", "/rpc", "/webhook",
                               "/callback", "/chatbot", "/ai/", "/generate",
                               "/integration", "/connector", "/oembed")) \
            or path.endswith(("/graphql", "/rpc")):
        return "integration"

    # 6. config — settings / install / feature config / metadata probes
    if any(x in path for x in ("/config", "/setting", "/preference", "/install",
                               "/upgrade", "/feature", "langimport", "robots.txt",
                               "sitemap", "swagger", "openapi", ".well-known",
                               "/healthz", "/status", "/version", "/metrics")):
        return "config"

    # 7. static — asset-ish path patterns (extension case handled up top)
    if any(x in path for x in ("/theme/", "/assets/", "/static/", "/media/",
                               "/pix/", "/lib/editor", "/amd/src/", "tinymce",
                               "_recorder", "imagemodal", "iconmap", "jsrev",
                               "/fonts/", "/img/", "/css/", "/js/")):
        return "static"

    # 8. content — the app's core domain resources. Broad on purpose: any path
    #    that looks like a real server resource (has an extension like .php/.aspx
    #    or is a multi-segment resource path) is domain content. This is the
    #    neutral replacement for per-product buckets (course/report/order/post…).
    if "." in last or len(segs) >= 2:
        return "content"

    # Single bare segment with no extension (/add, /list, /{id}) — too ambiguous
    # to label deterministically; route_fragment marks the phantom ones and the
    # LLM/agent decides the rest.
    return None


def apply_rule_categories(endpoints: list[ApiEndpoint]) -> int:
    """Apply deterministic categories in-place; return number newly categorized."""
    applied = 0
    for ep in endpoints:
        if ep.category:
            continue
        category = rule_category(ep)
        if category:
            ep.category = category
            applied += 1
    return applied


def _compact(ep: ApiEndpoint) -> str:
    """One-line, token-cheap description of an endpoint for the prompt."""
    params = ",".join(ep.param_names)
    return f"{ep.method.upper()} {ep.url_template} params=[{params}]"


def _batches(items: list[ApiEndpoint], size: int) -> list[list[ApiEndpoint]]:
    """Split a list into consecutive chunks of at most `size`."""
    return [items[i : i + size] for i in range(0, len(items), size)]


async def classify_endpoints(
    endpoints: list[ApiEndpoint], client: LLMClient, stats: ClassificationStats | None = None
) -> dict[str, str]:
    """Return `{endpoint.key(): category}` for the given endpoints.

    Batches up to 50 endpoints per LLM call. Returns `{}` when the client is
    disabled. If the budget is exhausted partway through, whatever has been
    classified so far is returned (the client yields None once over budget).
    """
    if not client.enabled or not endpoints:
        return {}

    system = (
        "You classify HTTP API endpoints discovered during an authorized recon "
        "scan. Assign each endpoint ONE lowercase, DOMAIN-NEUTRAL `category` from "
        "this closed set (these are technical roles, valid for any web app):\n"
        "  auth        - login/logout/token/session/oauth (the credential surface)\n"
        "  admin       - privileged config / roles / permissions / site admin\n"
        "  user        - the caller's OWN profile/account/settings\n"
        "  content     - the app's core domain resources (records, posts, orders,\n"
        "                courses, reports, search results) — the default for real\n"
        "                resource endpoints\n"
        "  file        - upload/download/file handling\n"
        "  integration - machine surface: graphql/rpc/webhook/3rd-party/chatbot\n"
        "  config      - app/server settings, install, feature flags, metadata\n"
        "  static      - assets / JS / CSS / media\n"
        "Pick the resource/role the endpoint serves — do NOT categorize by HTTP "
        "verb (a create/delete endpoint still gets its resource category; mutation "
        "is tracked separately). When unsure between a specific role and content, "
        "prefer content. Echo back the integer `i` you were given for each "
        "endpoint. Classify every endpoint."
    )

    schema = {
        "type": "object",
        "properties": {
            "classes": {
                "type": "array",
                "description": "One classification per endpoint.",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {
                            "type": "integer",
                            "description": "The endpoint index, echoed verbatim.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Coarse category for the endpoint.",
                        },
                    },
                    "required": ["i", "category"],
                },
            }
        },
        "required": ["classes"],
    }

    result: dict[str, str] = {}

    for batch in _batches(endpoints, _BATCH_SIZE):
        # Present a short index per endpoint; the model echoes the index (cheap)
        # rather than the long URL key. We map index -> key locally.
        index_to_key = {i: ep.key() for i, ep in enumerate(batch)}
        lines = [f"{i}: {_compact(ep)}" for i, ep in enumerate(batch)]
        user = (
            "Classify each endpoint below. Return one entry per endpoint, echoing "
            "its index `i`.\n" + "\n".join(lines)
        )

        if stats is not None:
            stats.llm_attempted += len(batch)
        response = await client.complete_json(
            system, user, schema, label="endpoint_classify"
        )
        if response is None:
            if stats is not None:
                stats.llm_failures += 1
            # None means disabled / over budget / hard error — no point trying
            # the remaining batches against the same dead client. Stop here.
            break

        mapped_this_batch = 0
        for entry in response.get("classes") or []:
            if not isinstance(entry, dict):
                continue
            # Accept the canonical "i" plus the aliases a weaker model commonly
            # emits ("index"/"idx") so a single key-name drift doesn't zero the
            # whole batch.
            idx = entry.get("i")
            if idx is None:
                idx = entry.get("index", entry.get("idx"))
            category = entry.get("category")
            if idx is None or not category:
                continue
            try:
                key = index_to_key[int(idx)]
            except (ValueError, KeyError, TypeError):
                continue
            result[key] = str(category)
            mapped_this_batch += 1
        if stats is not None:
            stats.llm_mapped += mapped_this_batch
            if mapped_this_batch == 0:
                stats.llm_failures += 1

    return result
