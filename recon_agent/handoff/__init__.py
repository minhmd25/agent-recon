"""Handoff layer (plan KE_HOACH §B).

Turns the recon store into artifacts the next phase (an OWASP-WSTG checklist
agent, run separately) consumes *by purpose* without re-reading everything:

  - target_profile.json : host-level facts (headers/cookies/fingerprint/...).
  - catalog.json        : faceted endpoints + forms + routes + edges + indexes.
  - workplan.json       : per-WSTG-item candidate lists (deterministic prune).

`catalog.ReconCatalog` is the in-memory accessor the agent uses to pull one slice
at a time. No database — plain JSON + dict indexes (see KE_HOACH §B.2 / §D).
"""
