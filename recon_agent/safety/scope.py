"""Scope guard (plan §5.1) — one of the two always-on protections.

Scope is *not* an ethics gate; it keeps the crawl from leaking onto real
third-party domains (which would both pollute the results and hit hosts the
operator never meant to touch). In experimental mode it is deliberately wide:

  - host allow-list ONLY (default = the target's host). Every path inside an
    allowed host is fair game — no path-prefix restriction.
  - robots.txt is ignored by default; `--respect-robots` (scope.respect_robots)
    flips it back on.

`--no-scope` (scope.enabled = False) disables the host check entirely, e.g. to
follow a cross-domain redirect on purpose.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from ..config import ScopeConfig


class ScopeGuard:
    """Decide whether a URL is allowed to be crawled.

    Two independent checks:
      - in_scope(): host allow-list (always applied unless scope disabled).
      - allowed_by_robots(): robots.txt Disallow rules (only when respect_robots).
    """

    def __init__(self, scope_config: ScopeConfig):
        self.config = scope_config
        # Normalize the allow-list once: lower-cased hostnames, port stripped.
        self._hosts: list[str] = [self._host_only(h) for h in scope_config.hosts if h]
        # origin -> [(is_allow, pattern)] parsed from User-agent: * groups.
        # A wildcard entry keeps set_robots(text) backwards compatible for
        # callers/tests that do not know the source origin.
        self._robots_rules: dict[str, list[tuple[bool, str]]] = {}

    # ---- host scope ----------------------------------------------------------

    @staticmethod
    def _host_only(netloc: str) -> str:
        """Strip userinfo/port from a netloc and lower-case it.

        Accepts a bare host ("example.com"), a netloc with port
        ("example.com:8080"), or a full netloc with credentials.
        """
        netloc = netloc.strip().lower()
        # Drop any "user:pass@" prefix.
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]
        # Drop a trailing ":port". Bracketed IPv6 hosts keep their brackets.
        if netloc.startswith("["):
            # [::1]:8080 -> [::1]
            return netloc.split("]", 1)[0] + "]" if "]" in netloc else netloc
        if ":" in netloc:
            netloc = netloc.split(":", 1)[0]
        return netloc

    def in_scope(self, url: str) -> bool:
        """True if `url`'s host is the target host or a subdomain of it.

        - Scope disabled  -> always True.
        - Empty/relative url (no netloc) -> True (same-origin, resolved later).
        - Otherwise the host must equal an allowed host, or be a subdomain of
          one (``api.example.com`` is in scope for ``example.com``).
        """
        if not self.config.enabled:
            return True
        if not url:
            return True
        host = self._host_only(urlparse(url).netloc)
        if not host:
            # No netloc => relative/same-origin reference; let the caller resolve.
            return True
        for allowed in self._hosts:
            if host == allowed or host.endswith("." + allowed):
                return True
        return False

    # ---- robots.txt ----------------------------------------------------------

    @staticmethod
    def _origin(url: str) -> str:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return ""
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"

    def set_robots(self, robots_txt: str, *, origin: str | None = None) -> None:
        """Parse Disallow rules under ``User-agent: *`` from a robots.txt body.

        Only the wildcard group is honoured — we do not present a custom UA, so
        the generic rules are the ones that apply to us. Rules are stored only
        for use when ``respect_robots`` is enabled; parsing is cheap and
        harmless otherwise. Rules are isolated per origin; re-parsing one host
        never replaces the policy loaded for another host.
        """
        rules: list[tuple[bool, str]] = []
        agents: set[str] = set()
        directives_started = False
        for raw in robots_txt.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            field, _, value = line.partition(":")
            field = field.strip().lower()
            value = value.strip()
            if field == "user-agent":
                # A user-agent after directives starts a new group. Consecutive
                # user-agent lines belong to the same group.
                if directives_started:
                    agents = set()
                    directives_started = False
                agents.add(value.lower())
            elif field in {"allow", "disallow"}:
                directives_started = True
                if "*" in agents and value:
                    rules.append((field == "allow", value))
        self._robots_rules[self._origin(origin) if origin else "*"] = rules

    def allowed_by_robots(self, url: str) -> bool:
        """True unless robots is respected AND the path is under a Disallow rule.

        - respect_robots False -> always True (experimental default).
        - Matching follows the robots prefix convention: a Disallow value is a
          prefix of the request path. ``*`` wildcards inside the value are
          supported (translated to a regex); a trailing ``$`` anchors the end.
        """
        if not self.config.respect_robots:
            return True
        parsed = urlparse(url)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        rules = self._robots_rules.get(
            self._origin(url), self._robots_rules.get("*", [])
        )
        matches = [
            (len(rule.rstrip("$")), is_allow)
            for is_allow, rule in rules
            if self._robots_match(rule, path)
        ]
        if not matches:
            return True
        # Longest rule wins; Allow wins an equally-specific tie.
        return max(matches, key=lambda item: (item[0], item[1]))[1]

    @staticmethod
    def _robots_match(rule: str, path: str) -> bool:
        """Match a single robots Disallow value against a path (prefix + globs)."""
        # Fast path: no wildcard/anchor -> plain prefix match.
        if "*" not in rule and "$" not in rule:
            return path.startswith(rule)
        anchored = rule.endswith("$")
        body = rule[:-1] if anchored else rule
        # Escape literals, then turn the robots "*" wildcard back into ".*".
        pattern = re.escape(body).replace(r"\*", ".*")
        pattern = "^" + pattern + ("$" if anchored else "")
        return re.match(pattern, path) is not None
