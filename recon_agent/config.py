"""Configuration — the single source of truth for every toggle.

Experimental mode (plan §0): the tool runs FULL-feature by default. Scope and
crawl budgets stay enabled because they keep discovery bounded. Safe mode uses
DOM semantics by default; application-specific allow/deny vocabulary belongs in
``PolicyConfig``.

Loaded from a YAML file and/or overridden by CLI flags. Uses pydantic so bad
config fails loudly and early.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator


class ScopeConfig(BaseModel):
    """What the crawler is allowed to touch."""

    # Host allow-list. Empty => derived from target_url at load time.
    hosts: list[str] = Field(default_factory=list)
    enabled: bool = True              # --no-scope sets this False
    respect_robots: bool = False      # experimental default: ignore robots
    # Path prefixes are intentionally NOT restricted in experimental mode.


class SafetyConfig(BaseModel):
    """Guardrails based on interaction semantics, not application copy."""

    safe_mode: bool = False
    # In safe mode, controls with no non-mutating DOM semantics are observed but
    # not clicked unless a policy allow-pattern opts them in.
    click_unclassified_controls: bool = False
    rate_limit_rps: float | None = None   # None => no throttle (experimental)
    submit_mutating_forms: bool = True    # aggressive default; safe_mode flips it
    require_auth: bool = False        # gate the run behind an explicit ack


class PolicyConfig(BaseModel):
    """Optional target/user policy kept outside the vocabulary-free core."""

    interaction_allow_patterns: list[str] = Field(default_factory=list)
    interaction_deny_patterns: list[str] = Field(default_factory=list)
    interaction_always_deny_patterns: list[str] = Field(default_factory=list)
    passive_probe_paths: list[str] = Field(default_factory=list)
    ignored_crawl_query_params: list[str] = Field(default_factory=list)
    navigation_query_params: list[str] = Field(default_factory=list)
    challenge_url_patterns: list[str] = Field(default_factory=list)
    challenge_status_codes: set[int] = Field(default_factory=set)

    @field_validator(
        "interaction_allow_patterns",
        "interaction_deny_patterns",
        "interaction_always_deny_patterns",
        "challenge_url_patterns",
    )
    @classmethod
    def _valid_regex_patterns(cls, values: list[str]) -> list[str]:
        for value in values:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"invalid regex pattern {value!r}: {exc}") from exc
        return values

    @field_validator("challenge_status_codes")
    @classmethod
    def _valid_status_codes(cls, values: set[int]) -> set[int]:
        if any(value < 100 or value > 999 for value in values):
            raise ValueError("challenge status codes must be between 100 and 999")
        return values

    @field_validator("passive_probe_paths")
    @classmethod
    def _valid_probe_paths(cls, values: list[str]) -> list[str]:
        if any(not value.startswith("/") for value in values):
            raise ValueError("passive probe paths must start with '/'")
        return values


class AuthConfig(BaseModel):
    """Authenticated recon: log in before crawling (plan §6.2, UC2).

    When enabled, Phase 0 navigates to the login page, fills the credential into
    the detected username/password fields, submits, and verifies the session is
    established — so the crawl sees pages/endpoints that require login. Field
    names are auto-detected from the form; override only if detection fails.
    """

    enabled: bool = False
    username: str | None = None
    password: str | None = None
    # Page that holds the login form. None => use target_url.
    login_url: str | None = None
    # Explicit field selectors/names — left None for auto-detection.
    username_field: str | None = None
    password_field: str | None = None
    # A substring that, if present in the post-login page, confirms success;
    # and one that, if present, means we are still logged out. Both optional —
    # the default check is "the login form is gone and the URL changed".
    success_text: str | None = None
    failure_text: str | None = None


class BudgetConfig(BaseModel):
    """Convergence limits — NOT safety. Stops infinite loops (crawl traps)."""

    max_pages: int = 500
    max_depth: int = 6
    # UI-state convergence: re-snapshot after every click and stop a route when
    # it keeps producing controls or click failures indefinitely.
    max_interactions_per_page: int = 50
    max_consecutive_interaction_failures: int = 5
    # Successful clicks can still be low-yield (for example, cycling every
    # column/tab on a leaderboard). Stop after a bounded dry streak and cap the
    # wall-clock time spent exploring one page, even when every click succeeds.
    max_consecutive_no_discovery_interactions: int = 5
    max_interaction_seconds_per_page: float = 20.0
    # Discovery-document URLs are passive hints, not a second crawl budget. Keep them from
    # starving routes discovered from the live application and sample repeated
    # URL families (for example /catalog/<value>/details) instead of visiting
    # every member.
    max_sitemap_urls: int = 60
    max_sitemap_urls_per_template: int = 2
    # Apply the same family quota to links/routes discovered dynamically. This
    # only activates after representative pages have equivalent UI-state
    # fingerprints; URL text alone never proves two states are interchangeable.
    max_pages_per_url_template: int = 5
    min_state_samples_per_family: int = Field(default=3, ge=2)
    state_similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    # Require a dominant cluster, while tolerating a bounded amount of runtime
    # noise from partial loads, experiments, or incidental popups.
    state_consensus_ratio: float = Field(default=0.75, gt=0.5, le=1.0)
    # Periodically probe a pruned family so a late structural outlier can reopen
    # it. Zero disables probes.
    family_probe_interval: int = Field(default=25, ge=0)
    # Once this many sibling pages hit the interaction-failure ceiling, later
    # pages in that family are harvested passively but not clicked.
    max_failed_pages_per_template: int = 2
    # Stop politely when the target starts rejecting consecutive page loads or
    # presents a known anti-automation challenge. A later run can resume with a
    # lower rate instead of spending the whole budget on 403 responses.
    max_consecutive_blocked_pages: int = 10
    stop_on_challenge: bool = True
    # A page budget alone is not a runtime budget: rich SPAs can spend a minute
    # clicking controls on one route. Zero disables this wall-clock ceiling.
    max_crawl_seconds: float = 600.0
    # Each JS discovery pass has its own wall-clock cap. Individual bundle
    # requests are also bounded so a dead CDN cannot delay report generation.
    max_js_scan_seconds: float = Field(default=30.0, ge=0)
    max_js_fetch_seconds: float = Field(default=5.0, ge=0)
    # Beyond this many distinct sibling values at one path position, treat the
    # segment as a parameter candidate. UI-state consensus is still required
    # before the browser queue prunes siblings.
    max_distinct_per_segment: int = 12
    max_llm_calls: int = 200
    max_llm_tokens: int = 500_000


class LLMConfig(BaseModel):
    """LLM provider, transport, credential, and retry settings."""

    enabled: bool = True              # --no-llm sets this False
    provider: str = "anthropic"
    model: str = "claude-opus-4-8"    # confirm id/pricing via the claude-api skill
    # Custom/relay endpoint. None => the official Anthropic API. Can also be set
    # from the env var named by `base_url_env` (so it picks up ANTHROPIC_BASE_URL).
    base_url: str | None = None
    base_url_env: str = "ANTHROPIC_BASE_URL"
    api_key_env: str = "ANTHROPIC_API_KEY"
    # Optional local secret file. It may contain the raw token or a dotenv line
    # matching api_key_env. Keep it gitignored and mode 0600.
    api_key_file: str | None = None
    # Relays commonly use a bearer token under ANTHROPIC_AUTH_TOKEN. "auto" reads
    # x-api-key from api_key_env, falling back to a bearer token from auth_token_env.
    auth_style: str = "auto"          # auto | x-api-key | bearer
    auth_token_env: str = "ANTHROPIC_AUTH_TOKEN"
    max_tokens_per_call: int = 1024
    request_timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_form_repair_attempts: int = Field(default=2, ge=0, le=3)
    max_js_enrichment_calls: int = Field(default=5, ge=0, le=20)
    max_js_enrichment_seconds: float = Field(default=30.0, ge=0)
    # Gating heuristic threshold: forms with more fields than this need the LLM.
    form_field_threshold: int = 3


class ReconConfig(BaseModel):
    """Top-level config object handed to the orchestrator."""

    target_url: str
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    log_level: str = "info"           # debug | info | warning | error

    headless: bool = True
    nav_timeout_ms: int = 15_000
    networkidle_ms: int = 2_000       # quiet window to consider a route "settled"
    output_dir: str = "./recon_output"
    output_per_run: bool = True       # write each run into a timestamped subfolder
    stop_after_phase: int | None = None   # for testing individual phases

    @field_validator("target_url")
    @classmethod
    def _must_have_scheme(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("target_url must start with http:// or https://")
        return v

    def finalize(self) -> ReconConfig:
        """Derive defaults that depend on other fields (call after load)."""
        if not self.scope.hosts:
            from urllib.parse import urlparse

            host = urlparse(self.target_url).netloc
            if host:
                self.scope.hosts = [host]
        return self

    @property
    def effective_rate_limit_rps(self) -> float | None:
        """Return the explicit rate, or a conservative safe-mode default.

        Historically ``safe_mode`` still ran page visits and clicks flat-out
        unless a rate was repeated in every config. That made safe scans prone
        to WAF challenges. Aggressive mode keeps the old unlimited default;
        safe mode defaults to two top-level actions per second.
        """
        if self.safety.rate_limit_rps is not None:
            return self.safety.rate_limit_rps
        return 2.0 if self.safety.safe_mode else None

    @classmethod
    def from_yaml(cls, path: str, *, target_url: str | None = None) -> ReconConfig:
        import yaml  # PyYAML ships with most envs; listed as a dep

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        # Apply the CLI target before validation/finalization. This ensures an
        # invalid override is rejected and an implicit scope host is derived from
        # the new target rather than retained from the YAML target.
        if target_url is not None:
            data["target_url"] = target_url
        return cls(**data).finalize()
