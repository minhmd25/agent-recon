"""CLI entry point: python -m recon_agent ...

Experimental-mode defaults (full-feature). Flags only ADD guardrails:
  --safe-mode        turn on the full destructive deny-list + idempotent-only forms
  --no-llm           deterministic crawl only (0 token)
  --no-scope         disable host scoping (follow cross-domain)
  --respect-robots   honor robots.txt
  --rate-limit RPS   throttle requests per host
  --stop-after-phase N
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .config import ReconConfig
from .orchestrator import ReconOrchestrator


def build_config(args: argparse.Namespace) -> ReconConfig:
    if args.config:
        config = ReconConfig.from_yaml(args.config)
        if args.url:
            config.target_url = args.url
    else:
        if not args.url:
            raise SystemExit("error: provide --url or --config")
        config = ReconConfig(target_url=args.url)

    # CLI overrides (only ever tighten or toggle)
    if args.safe_mode:
        config.safety.safe_mode = True
        config.safety.submit_mutating_forms = False
    if args.no_llm:
        config.llm.enabled = False
    if args.no_scope:
        config.scope.enabled = False
    if args.respect_robots:
        config.scope.respect_robots = True
    if args.rate_limit is not None:
        config.safety.rate_limit_rps = args.rate_limit
    if args.headful:
        config.headless = False
    if args.stop_after_phase is not None:
        config.stop_after_phase = args.stop_after_phase
    if args.output:
        config.output_dir = args.output
    if args.max_pages is not None:
        config.budget.max_pages = args.max_pages
    if args.llm_base_url:
        config.llm.base_url = args.llm_base_url
    if args.llm_model:
        config.llm.model = args.llm_model
    if args.llm_provider:
        config.llm.provider = args.llm_provider
    if args.llm_auth:
        config.llm.auth_style = args.llm_auth
    if args.form_fill_mode:
        config.llm.form_fill_mode = args.form_fill_mode

    # Authenticated recon
    if args.username is not None:
        config.auth.username = args.username
        config.auth.enabled = True
    if args.password is not None:
        config.auth.password = args.password
        config.auth.enabled = True
    if args.login_url:
        config.auth.login_url = args.login_url
        config.auth.enabled = True
    if args.auth_field:
        for pair in args.auth_field:
            key, sep, value = pair.partition("=")
            if not sep or not key.strip():
                raise SystemExit(f"error: --auth-field expects KEY=VALUE, got {pair!r}")
            config.auth.extra_fields[key.strip()] = value
        config.auth.enabled = True
    if args.storage_state:
        config.auth.storage_state_path = args.storage_state
    if args.login_mode:
        config.auth.login_mode = args.login_mode
    if args.no_auth:
        config.auth.enabled = False

    # Log level
    if args.verbose:
        config.log_level = "debug"
    elif args.quiet:
        config.log_level = "warning"

    return config.finalize()


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="recon-agent",
        description="Hybrid recon agent (SPA-first). Full-feature by default; "
        "flags add guardrails.",
    )
    p.add_argument("--url", help="target URL (http/https)")
    p.add_argument("--config", help="path to YAML config")
    p.add_argument("--output", help="output dir for reports")
    p.add_argument("--safe-mode", action="store_true",
                   help="enable destructive deny-list + idempotent-only form submit")
    p.add_argument("--no-llm", action="store_true", help="deterministic crawl only")
    p.add_argument("--no-scope", action="store_true", help="disable host scoping")
    p.add_argument("--respect-robots", action="store_true", help="honor robots.txt")
    p.add_argument("--rate-limit", type=float, default=None,
                   help="requests per second per host")
    p.add_argument("--headful", action="store_true", help="show the browser")
    p.add_argument("--max-pages", type=int, default=None, help="crawl budget")
    p.add_argument("--stop-after-phase", type=int, default=None,
                   help="0=boot 1=passive 2=crawl 3=agent")
    p.add_argument("--llm-base-url", default=None,
                   help="custom Anthropic-compatible endpoint, e.g. "
                        "http://localhost:20128/v1")
    p.add_argument("--llm-model", default=None,
                    help="model id for the endpoint, e.g. cc/claude-opus-4-8")
    p.add_argument("--llm-provider", choices=["anthropic", "openai", "fake"],
                   default=None, help="LLM API format/provider")
    p.add_argument("--llm-auth", choices=["auto", "x-api-key", "bearer", "none"],
                   default=None, help="auth style for the LLM endpoint "
                   "(bearer for most relays)")
    p.add_argument("--form-fill-mode", choices=["auto", "always"], default=None,
                   help="auto=heuristic first; always=ask LLM for every form")
    # Authenticated recon
    p.add_argument("--username", default=None,
                   help="log in with this username before crawling")
    p.add_argument("--password", default=None, help="password for --username")
    p.add_argument("--login-url", default=None,
                   help="page holding the login form (default: target URL)")
    p.add_argument("--auth-field", action="append", metavar="KEY=VALUE",
                   help="extra login value the agent maps onto a non-standard "
                        "field (tenant/company/domain). Repeatable. "
                        "e.g. --auth-field tenant='Công ty A'")
    p.add_argument("--storage-state", default=None,
                   help="path to persist/reuse the authenticated Playwright "
                        "storage_state (skip login on re-runs)")
    p.add_argument("--login-mode", choices=["auto", "always", "never"], default=None,
                   help="auto=agent for hard forms; always=always use the agent; "
                        "never=deterministic only")
    p.add_argument("--no-auth", action="store_true",
                   help="disable login even if configured")
    # Logging verbosity
    p.add_argument("-v", "--verbose", action="store_true",
                   help="debug-level logging")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="warnings and errors only")
    return p.parse_args(argv)


# Playwright fires some navigation work as background futures we don't await
# (a page that redirects/aborts under us during the crawl). When such a future
# carries an exception nobody retrieves, asyncio logs the whole traceback at
# ERROR — alarming noise for a benign, already-handled "the page navigated away"
# event. These signatures are the ones we observe and deliberately tolerate.
_BENIGN_ASYNC_ERRORS = (
    "ERR_ABORTED",
    "ERR_NETWORK_CHANGED",
    "adopt element handle from a different document",
    "interrupted by another navigation",
    "Target page, context or browser has been closed",
)


def _install_benign_exception_handler() -> None:
    """Downgrade known-benign unretrieved Playwright future errors to one debug
    line; let every other loop exception through unchanged."""
    loop = asyncio.get_running_loop()
    default = loop.get_exception_handler()

    def handler(loop, context):
        exc = context.get("exception")
        message = f"{context.get('message', '')} {exc!r}"
        if any(sig in message for sig in _BENIGN_ASYNC_ERRORS):
            from .logsetup import get_logger
            get_logger("net").debug("ignored benign async error: %s",
                                    message.strip()[:160])
            return
        if default is not None:
            default(loop, context)
        else:
            loop.default_exception_handler(context)

    loop.set_exception_handler(handler)


async def _run(config: ReconConfig) -> dict:
    _install_benign_exception_handler()
    orch = ReconOrchestrator(config)
    return await orch.run()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    config = build_config(args).prepare_output_dir()

    # Initialize streaming logs before anything runs.
    from .logsetup import setup_logging

    log_path = os.path.join(config.output_dir, "recon.log")
    setup_logging(config.log_level, log_path)

    # Build a transient client just to report its resolved LLM status/endpoint.
    from .agent.client import LLMClient

    _probe = LLMClient(config.llm, config.budget)
    llm_status = "off"
    if config.llm.enabled:
        default_endpoint = (
            "api.openai.com" if config.llm.provider == "openai" else "api.anthropic.com"
        )
        endpoint = _probe._resolve_base_url() or default_endpoint
        llm_status = (
            f"on ({config.llm.provider}:{config.llm.model} @ {endpoint})"
            if _probe.enabled
            else "DISABLED (no credential found)"
        )
    auth_status = (
        f"as {config.auth.username}" if config.auth.enabled else "anonymous"
    )
    print(f"[recon-agent] target={config.target_url} "
          f"mode={'safe' if config.safety.safe_mode else 'aggressive'} "
          f"auth={auth_status} "
          f"llm={llm_status} "
          f"scope={config.scope.hosts if config.scope.enabled else 'OFF'}")
    print(f"[recon-agent] output={config.output_dir}")
    result = asyncio.run(_run(config))
    stats = result["export"]["stats"]
    meta = result["meta"]
    if config.auth.enabled:
        print(f"[recon-agent] auth: "
              f"{'logged in as ' + str(meta.get('auth_user')) if meta.get('authenticated') else 'NOT authenticated'}")
    print(f"[recon-agent] done: {stats['api_count']} api endpoints, "
          f"{stats['route_count']} routes, {stats['form_count']} forms, "
          f"{stats['action_count']} actions")
    print(f"[recon-agent] reports: {result['json_path']}  {result['md_path']}")
    print(f"[recon-agent] log: {result['log_path']}")
    print(f"[recon-agent] llm: {meta['llm_calls']} calls, {meta['llm_tokens']} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
