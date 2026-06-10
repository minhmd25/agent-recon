"""Target Profile builder (plan KE_HOACH §B.4) — host-level facts, 0 token.

A single object capturing what the host-level WSTG items (TLS/HSTS, cookie
attributes, CORS, clickjacking headers, server fingerprint, ...) need — so those
checks never touch the endpoint list at all. Built once in Phase 1 from the base
response headers + context cookies; everything is best-effort and degrades to
empty/None rather than failing the run.
"""

from __future__ import annotations

from ..logsetup import get_logger

log = get_logger(__name__)

# Response headers worth recording verbatim for the profile.
_SECURITY_HEADERS = (
    "content-security-policy",
    "x-frame-options",
    "x-content-type-options",
    "referrer-policy",
    "permissions-policy",
    "strict-transport-security",
)
_CORS_HEADERS = (
    "access-control-allow-origin",
    "access-control-allow-credentials",
)


def _cookie_view(c: dict) -> dict:
    return {
        "name": c.get("name"),
        "secure": bool(c.get("secure")),
        "httponly": bool(c.get("httpOnly")),
        "samesite": c.get("sameSite"),
    }


async def build_target_profile(engine, config, *, robots_present: bool = False) -> dict:
    """Assemble the host-level profile from base response headers + cookies."""
    target = config.target_url
    meta = await engine.fetch_meta(target) or {}
    headers = {str(k).lower(): v for k, v in (meta.get("headers") or {}).items()}
    cookies = await engine.cookies()

    profile = {
        "target_url": target,
        "scope_hosts": list(getattr(config.scope, "hosts", []) or []),
        "https": target.lower().startswith("https://"),
        "base_status": meta.get("status"),
        "tls": {
            # A genuine TLS handshake probe needs more than headless headers; HSTS
            # presence is the reliable, header-derived signal we can record here.
            "hsts": "strict-transport-security" in headers,
        },
        "fingerprint": {
            "server": headers.get("server"),
            "x_powered_by": headers.get("x-powered-by"),
        },
        "security_headers": {h: headers.get(h) for h in _SECURITY_HEADERS},
        "cors": {h: headers.get(h) for h in _CORS_HEADERS},
        "cookies": [_cookie_view(c) for c in cookies],
        "metafiles": {"robots": bool(robots_present)},
    }
    log.info("target profile: server=%s, %d cookie(s), hsts=%s",
             profile["fingerprint"]["server"], len(profile["cookies"]),
             profile["tls"]["hsts"])
    return profile
