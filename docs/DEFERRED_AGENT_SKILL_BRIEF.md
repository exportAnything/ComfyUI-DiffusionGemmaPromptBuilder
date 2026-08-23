# Deferred DiffusionGemma Agent Skill Brief

Status: **Pinned for post-hardening implementation.** This document is intentionally outside `.agents/skills`, so Codex and other compatible agents do not discover or invoke an operating contract that is not finished yet.

Pinned: 2026-08-23

## Canonical skill identity

```yaml
name: diffusiongemma-director
description: Configure, run, validate, and troubleshoot DiffusionGemma Director LTX and MiniMax-H3 workflows in a user's local ComfyUI through an available local operations interface. Use for this package's target profiles, reference preparation, soundtrack and performance routing, native-shot and generation-lane planning, identity relay, contract failures, queueing, or output verification; do not use for unrelated ComfyUI graphs or generic prompt writing.
```

Treat that `name` and `description` as the canonical starting point when the active skill is created. Revise them only if the hardened public surface materially changes the skill's scope or trigger boundary.

## Intended outcome

The eventual skill should translate an ordinary-language production request plus user-supplied images, video, or audio into a correctly configured DiffusionGemma workflow; operate it through an available local ComfyUI interface; diagnose contract or runtime failures; and verify actual branch media output rather than treating a completed queue as proof of generation.

The skill supplies operating knowledge. It does not itself grant filesystem, browser, model-download, or ComfyUI execution access. Those capabilities must come from explicitly available tools, ideally a local ComfyUI MCP server declared as a plugin dependency.

## Boundaries to preserve

- Keep local ComfyUI as the default execution target. Use cloud generation only when the user explicitly requests it.
- Never bypass the Director's fail-closed gate or silently weaken a Project Master, identity, soundtrack-hash, timing, or prompt-validation contract.
- Distinguish MiniMax-H3 native `[Shot N]` blocks from duration-bounded H3 generation lanes.
- Treat Natural, Dance, and Lyrics as mutually exclusive performance authorities. Written lyrics are not a timing schedule without verified timed-lyrics evidence.
- Keep clean identity references authoritative. Previous-lane relay is optional continuity evidence, not a replacement identity source.
- Preserve the selected soundtrack source, pristine final audio, exact retained-frame clock, and user-selected camera intent.
- Require fresh authorization before downloads, installs, external publication, destructive changes, or other actions not already placed in scope.

## Hardening exit criteria

Promote this brief to `.agents/skills/diffusiongemma-director/SKILL.md`, or package it in an installable plugin, only after:

- the exported node ids, widget contracts, and workflow migration policy are intentionally versioned;
- the checked-in production workflow passes a clean-install graph and dependency audit;
- the local ComfyUI operations/MCP interface needed by the skill is stable and documented;
- validation errors, cache refresh/reuse behavior, lane assembly, and media-output checks have repeatable tests;
- required versus optional models and custom-node packs are expressed without machine-specific paths;
- representative Natural, Dance, Lyrics, upload-song, identity-relay, long-duration, and failure-recovery requests have been forward-tested.

## Expected active-skill structure

```text
diffusiongemma-director/
|-- SKILL.md
|-- agents/
|   `-- openai.yaml
`-- references/
    |-- workflow-modes.md
    |-- node-contracts.md
    `-- troubleshooting.md
```

Keep the final `SKILL.md` concise. Route only mode-specific contracts and troubleshooting details into the references, and add a deterministic script only if repeated workflow inspection cannot be expressed reliably through the ComfyUI operations interface itself.
