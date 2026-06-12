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

import os
from datetime import datetime
from typing import Literal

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
    safe_submit_get_forms: bool = False   # safe-mode default: record forms, do not submit
    require_auth: bool = False        # gate the run behind an explicit ack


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
    # A substring that, if present in the post-login URL/body, confirms success;
    # and one that, if present in the body, means we are still logged out. Both
    # optional — the default check is "URL changed away from login OR the login
    # form is gone".
    success_url_contains: str | None = None
    success_text: str | None = None
    failure_text: str | None = None

    # --- agent-driven login (plan KE_HOACH §A) ------------------------------
    # Extra credential values the agent maps onto non-standard login fields:
    # tenant/company dropdowns, domain, customer code, etc. The agent decides
    # which form control each value belongs to. e.g. {"tenant": "Công ty A"}.
    extra_fields: dict[str, str] = Field(default_factory=dict)
    # When to let the LLM plan the login instead of the deterministic path:
    #   auto  -> deterministic only for a trivial user+pass+submit form; the
    #            agent handles anything else (extra fields, <select>, multi-step)
    #            and is also used as a fallback when the deterministic try fails.
    #   always-> always plan with the agent (skip the deterministic fast-path).
    #   never -> deterministic only (legacy behaviour; never call the LLM).
    login_mode: Literal["auto", "always", "never"] = "auto"
    # Persisted Playwright storage_state (cookies + localStorage). When set and
    # the file exists, the browser starts from it and login is skipped if the
    # session is still valid; after a fresh login the state is written back here.
    storage_state_path: str | None = None
    # Bounds for the agent login loop so a planner can never spin forever.
    login_max_steps: int = 6          # max execute→verify rounds (multi-step)
    login_max_llm_calls: int = 3      # max planner calls for one login


class BudgetConfig(BaseModel):
    """Convergence limits — NOT safety. Stops infinite loops (crawl traps).

    On a large real app (e.g. a Moodle admin), a single page can hold dozens of
    buttons/forms and each interaction waits on the network — so an unbounded
    crawl never finishes and *looks* like a loop. Two time bounds make it always
    terminate regardless of how big the surface is:
      - max_seconds:          global wall-clock budget for the whole crawl phase.
      - max_seconds_per_page: bound on time spent interacting with one page.
    Plus max_interactions_per_page caps clicks/forms per page so one dense page
    can't starve the rest of the crawl.
    """

    max_pages: int = 300
    max_depth: int = 6
    # Beyond this many distinct sibling values at one path position, treat the
    # segment as a parameter (collapse to {slug}) — kills calendar/faceted traps.
    max_distinct_per_segment: int = 12
    max_llm_calls: int = 200
    max_llm_tokens: int = 500_000
    # Time budgets (seconds). 0/None => unbounded (not recommended on real apps).
    max_seconds: float | None = 1800.0        # whole crawl phase
    max_seconds_per_page: float | None = 22.0  # one page's interactions (clamped)
    # Hard ceiling on a SINGLE interaction (one click/submit + its follow-up nav).
    # This is what actually prevents one hung op from blowing the page budget:
    # the per-page/global deadlines are only checked *between* interactions, so a
    # single slow navigation (e.g. a goto bounded by nav_timeout_ms) could exceed
    # them. Wrapping each interaction in this timeout keeps the budget honest.
    max_seconds_per_interaction: float | None = 8.0
    # Hard cap on interactions (clicks + form submits) per page.
    max_interactions_per_page: int = 15
    # How many distinct URLs sharing one canonical template to actually visit
    # (e.g. /admin/settings.php?section=<plugin> has hundreds of variants — they
    # share a handler, so a few representatives are enough). The crawler dedupes
    # by template; this caps how many concrete variants of a template it visits
    # before treating the rest as redundant. Prevents query-value traps from
    # dominating the queue while still sampling a few real variants.
    max_variants_per_template: int = 3


class LLMConfig(BaseModel):
    """LLM provider settings. Provider-agnostic; Anthropic is the default.

    Works with any Anthropic-compatible endpoint (the official API, or a local
    relay like http://localhost:20128/v1). Point `base_url` at the relay and set
    `auth_style` to "bearer" if it expects `Authorization: Bearer <token>`
    instead of the official `x-api-key` header.
    """

    enabled: bool = True              # --no-llm sets this False
    provider: str = "anthropic"       # anthropic | openai | fake
    model: str = "claude-opus-4-8"    # confirm id/pricing via the claude-api skill
    # Custom/relay endpoint. None => the official Anthropic API. Can also be set
    # from the env var named by `base_url_env` (so it picks up ANTHROPIC_BASE_URL).
    base_url: str | None = None
    base_url_env: str = "ANTHROPIC_BASE_URL"
    api_key_env: str = "ANTHROPIC_API_KEY"
    # Relays commonly use a bearer token under ANTHROPIC_AUTH_TOKEN. "auto" reads
    # x-api-key from api_key_env, falling back to a bearer token from auth_token_env.
    # "none" is for local relays that do not require auth.
    auth_style: str = "auto"          # auto | x-api-key | bearer | none
    auth_token_env: str = "ANTHROPIC_AUTH_TOKEN"
    max_tokens_per_call: int = 2048   # headroom so a full classify batch's JSON isn't truncated
    # Gating heuristic threshold: forms with more fields than this need the LLM.
    form_field_threshold: int = 3
    # "auto": heuristic first, LLM only for hard forms. "always": call the LLM
    # for every discovered fillable form and only fall back to heuristics if it fails.
    form_fill_mode: str = "auto"       # auto | always
    max_classify_endpoints: int = 120   # LLM only sees ambiguous endpoints after rules


class ReconConfig(BaseModel):
    """Top-level config object handed to the orchestrator."""

    target_url: str
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    log_level: str = "info"           # debug | info | warning | error

    headless: bool = True
    nav_timeout_ms: int = 15_000
    networkidle_ms: int = 1_000       # quiet window to consider a route "settled"
    output_dir: str = "./recon_output"
    output_run_dir: str | None = None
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

    def prepare_output_dir(self) -> ReconConfig:
        """Create a unique timestamped output folder for this run.

        `output_dir` is treated as the base directory configured by the user.
        Once prepared, `output_dir` points at the concrete run directory so the
        rest of the pipeline can keep writing report.json/report.md/recon.log
        without knowing about the base/run split.
        """
        if self.output_run_dir:
            return self

        base_dir = self.output_dir
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = os.path.join(base_dir, stamp)
        suffix = 2
        while os.path.exists(candidate):
            candidate = os.path.join(base_dir, f"{stamp}-{suffix:02d}")
            suffix += 1

        os.makedirs(candidate, exist_ok=False)
        self.output_run_dir = candidate
        self.output_dir = candidate
        return self

    @classmethod
    def from_yaml(cls, path: str) -> ReconConfig:
        import yaml  # PyYAML ships with most envs; listed as a dep

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(**data).finalize()
