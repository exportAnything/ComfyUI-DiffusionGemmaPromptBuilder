# Changelog

All notable changes to DiffusionGemma Director are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); version numbers continue to follow the package metadata in `pyproject.toml`.

## [0.3.0] - 2026-12-18

### Added

- Added in-process MiniMax H3 prompt authoring for T2VA, FL2VA, multi-reference Ref2VA, and H3 Image editing, with explicit Ref2VA transfer and H3 Image edit controls for standard generation, character swaps, face swaps, and custom scopes.
- Added the optional Video Studio Film Director. DiffusionGemma authors a short directing plan; the host validates it and compiles each shot into the exact six-section native H3 prompt. Plans are review-first and cached by creative identity, reference identity, soundtrack identity, and directing recipe.
- Added a Film Director golden corpus from one measured, plan-only pilot plus four offline adversarial cases, with a measurement report for acceptance, repair, model-call, and node-versus-queue timings.

### Changed

- The default H3 path uses one authoring call and at most one focused repair. Deterministic transport and contract repairs handle bounded formatting defects; objective native H3 validation remains the readiness gate.
- Existing saved Ref2VA graphs with the legacy twelve-value widget layout are migrated automatically: the frontend inserts the standard Ref2VA task and preserves the prior shot-count override. Save the graph to persist the migrated layout. The H3 Image target profile is new in this release.
- The Film Director's model-authored output is a shot-direction plan, not final H3 text. The host owns references, retention policy, timing, and final H3 prompt compilation; the sequence planner receives those compiled prompts.
- Refreshed the shipped front-end examples for the new task controls. Unified the Film Director and Video Studio nodes under one `prompt/diffusiongemma/video-studio` menu.
- Removed the separate thirty-seven-node Advertisement surface from this release line. The campaign work stays on the `codex/advertisement-workflow` branch, and the shipped front-end examples carry the review-draft notes.

### Fixed

- Prevented model-authored H3 section headings and extra top-level fields from bypassing the strict native packet validator; bounded repair tests cover malformed shot counts, subject usage, backend-option leakage, and native-section authoring.
- Kept upload routing lazy so selecting Upload song bypasses ACE-Step generation while sharing the established song QC, hash lock, excerpt, H3 conditioning, and final-mix path.
- Declared PyAV (`av>=12.0.0`) in `requirements.txt` and the package metadata. The Video Studio sequence nodes import `av` at load time, so a fresh install previously failed on that import.

### Repository hygiene

- Kept generated runtime media and local model outputs out of the package; retained versioned schemas, workflow examples, integrity manifests, and offline corpus fixtures needed to review the release. Deleted the fifty-nine tracked files (nodes, schemas, examples, tools, tests, and documents) that belonged to the removed surface.

## [0.2.0] - 2026-08-07

### Added

- Introduced the model-specific DiffusionGemma Director core, grounding guard, fail-closed generation gates, LTX and MiniMax-H3 target profiles, and packaged example workflows.
