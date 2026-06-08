"""Configuration — the single source of truth for every toggle.

Experimental mode (plan §0): the tool runs FULL-feature by default. Every safety
guard is opt-in via a flag here. Two guards stay on because they protect the tool
itself, not for ethics:
  - logout guard (clicking logout kills the auth session mid-crawl)
  - scope (host-only; stops the crawl leaking onto real third-party domains)
  - crawl budget (the only thing that makes the crawl *converge*)

Loaded from a YAML file and/or overridden by CLI flags. Uses pydantic so bad
config fails loudly and early.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ScopeConfig(BaseModel):
    """What the crawler is allowed to touch."""

    # Host allow-list. Empty => derived from target_url at load time.
    hosts: list[str] = Field(default_factory=list)
    enabled: bool = True              # --no-scope sets this False
    respect_robots: bool = False      # experimental default: ignore robots
    # Path prefixes are intentionally NOT restricted in experimental mode.


class SafetyConfig(BaseModel):
    """Guardrails — all default OFF except the tool-protecting ones."""

    safe_mode: bool = False           # master switch: turns the full deny-list on
    # Logout guard is ALWAYS on regardless of safe_mode (see guards.py).
    rate_limit_rps: float | None = None   # None => no throttle (experimental)
    submit_mutating_forms: bool = True    # aggressive default; safe_mode flips it
    require_auth: bool = False        # gate the run behind an explicit ack


class BudgetConfig(BaseModel):
    """Convergence limits — NOT safety. Stops infinite loops (crawl traps)."""

    max_pages: int = 500
    max_depth: int = 6
    # Beyond this many distinct sibling values at one path position, treat the
    # segment as a parameter (collapse to {slug}) — kills calendar/faceted traps.
    max_distinct_per_segment: int = 12
    max_llm_calls: int = 200
    max_llm_tokens: int = 500_000


class LLMConfig(BaseModel):
    """LLM provider settings. Provider-agnostic; Anthropic is the default.

    Works with any Anthropic-compatible endpoint (the official API, or a local
    relay like http://localhost:20128/v1). Point `base_url` at the relay and set
    `auth_style` to "bearer" if it expects `Authorization: Bearer <token>`
    instead of the official `x-api-key` header.
    """

    enabled: bool = True              # --no-llm sets this False
    provider: str = "anthropic"
    model: str = "claude-opus-4-8"    # confirm id/pricing via the claude-api skill
    # Custom/relay endpoint. None => the official Anthropic API. Can also be set
    # from the env var named by `base_url_env` (so it picks up ANTHROPIC_BASE_URL).
    base_url: str | None = None
    base_url_env: str = "ANTHROPIC_BASE_URL"
    api_key_env: str = "ANTHROPIC_API_KEY"
    # Relays commonly use a bearer token under ANTHROPIC_AUTH_TOKEN. "auto" reads
    # x-api-key from api_key_env, falling back to a bearer token from auth_token_env.
    auth_style: str = "auto"          # auto | x-api-key | bearer
    auth_token_env: str = "ANTHROPIC_AUTH_TOKEN"
    max_tokens_per_call: int = 1024
    # Gating heuristic threshold: forms with more fields than this need the LLM.
    form_field_threshold: int = 3


class ReconConfig(BaseModel):
    """Top-level config object handed to the orchestrator."""

    target_url: str
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    headless: bool = True
    nav_timeout_ms: int = 15_000
    networkidle_ms: int = 2_000       # quiet window to consider a route "settled"
    output_dir: str = "./recon_output"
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

    @classmethod
    def from_yaml(cls, path: str) -> ReconConfig:
        import yaml  # PyYAML ships with most envs; listed as a dep

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(**data).finalize()
