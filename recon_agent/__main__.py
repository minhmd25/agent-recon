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
import sys

from .config import ReconConfig
from .orchestrator import ReconOrchestrator


def build_config(args: argparse.Namespace) -> ReconConfig:
    if args.config:
        config = ReconConfig.from_yaml(args.config, target_url=args.url)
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
    if args.llm_auth:
        config.llm.auth_style = args.llm_auth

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
    if args.no_auth:
        config.auth.enabled = False

    # Log level
    if args.verbose:
        config.log_level = "debug"
    elif args.quiet:
        config.log_level = "warning"

    # CLI overrides mutate an already-built model. Re-validate the final shape so
    # command-line values get the same guarantees as YAML/model construction.
    return ReconConfig.model_validate(config.model_dump()).finalize()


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
    p.add_argument("--llm-auth", choices=["auto", "x-api-key", "bearer"],
                   default=None, help="auth style for the LLM endpoint "
                   "(bearer for most relays)")
    # Authenticated recon
    p.add_argument("--username", default=None,
                   help="log in with this username before crawling")
    p.add_argument("--password", default=None, help="password for --username")
    p.add_argument("--login-url", default=None,
                   help="page holding the login form (default: target URL)")
    p.add_argument("--no-auth", action="store_true",
                   help="disable login even if configured")
    # Logging verbosity
    p.add_argument("-v", "--verbose", action="store_true",
                   help="debug-level logging")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="warnings and errors only")
    return p.parse_args(argv)


async def _run(config: ReconConfig) -> dict:
    orch = ReconOrchestrator(config)
    return await orch.run()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    config = build_config(args)

    # Initialize streaming logs before anything runs.
    from .logsetup import setup_logging

    setup_logging(config.log_level)

    # Build a transient client just to report its resolved LLM status/endpoint.
    from .agent.client import LLMClient

    _probe = LLMClient(config.llm, config.budget)
    llm_status = "off"
    if config.llm.enabled:
        endpoint = _probe._resolve_base_url() or "api.anthropic.com"
        llm_status = (
            f"on ({config.llm.model} @ {endpoint})"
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
    result = asyncio.run(_run(config))
    stats = result["export"]["stats"]
    meta = result["meta"]
    if config.auth.enabled:
        print(f"[recon-agent] auth: "
              f"{'logged in as ' + str(meta.get('auth_user')) if meta.get('authenticated') else 'NOT authenticated'}")
    print(
        f"[recon-agent] done: {stats['api_count']} observed/declared APIs, "
        f"{stats.get('candidate_count', 0)} inferred candidates, "
        f"{stats.get('document_count', 0) + stats.get('navigation_count', 0)} pages/navigation, "
        f"{stats['route_count']} routes, {stats['form_count']} forms, "
        f"{stats['action_count']} actions"
    )
    print(f"[recon-agent] reports: {result['json_path']}  {result['md_path']}")
    print(f"[recon-agent] llm: {meta['llm_calls']} calls, {meta['llm_tokens']} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
