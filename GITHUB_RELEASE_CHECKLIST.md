# GitHub and Comfy Registry Release Checklist

Use this checklist from the standalone `ComfyUI-DiffusionGemmaPromptBuilder` repository before pushing or publishing a release.

## Product Boundary

- Keep the exported surface at fifty node ids, grouped by the menu each node appears in:
  - sixteen Director core and profile ids under `prompt/diffusiongemma`: Model Loader, Context Hub, CoT Generator, JSON Splitter, Generation Gate, Branch Generation Gate, Grounding Guard Settings, H3 Reference Context, H3 FL2VA Frame Context, the LTX-2.5, MiniMax-H3, MiniMax-H3 Image, Ideogram 4, and Qwen Image Edit 2511 target profiles, the Qwen Image Edit Prompt helper, and the deprecated universal Target Profile retained for saved-workflow compatibility
  - three reference-preparation helpers under `prompt/diffusiongemma/optional`: Reference Prep, H3 Reference Pair Prep, and H3 Reference Policy
  - eleven audio and music-video controls under `prompt/diffusiongemma/audio-production`, including the Timed Lyrics Analyzer
  - one `prompt/diffusiongemma/music` id: Stagecraft Music Director Plan
  - six production-planning controls under `prompt/diffusiongemma/production-planning`: Project Master Contract, Audio-Aware H3 Multi-Shot Planner, H3 Relay Reference Gate, H3 Shot Seed Fanout, H3 Shot Assembler, and Multi-Format Delivery Planner
  - eleven Film Director and Video Studio nodes under the single `prompt/diffusiongemma/video-studio` menu: Film Director, Screenplay, Sequence Plan, Song Draft, H3 Models, Fast H3 Range Models, H3 Range Render, Sequence Render, Music3 Song, ACE15 Song, and Soundtrack. No bundled example graph covers this menu yet, so validate it on a freshly wired graph.
  - two experimental SplatStage planners under `prompt/diffusiongemma/experimental-motion-planning`
- Keep the two SplatStage planners visibly experimental. Their mapping ids stay compatible, their display names end in `(Experimental)`, and their category is `prompt/diffusiongemma/experimental-motion-planning`.
- Confirm `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` contain the same fifty ids, with one display name for every class id and no duplicate id.
- Treat `ltx_reframe.py` and the reframe workflows as unexported prototypes. Do not describe them as installed nodes unless the package entry point and frontend are deliberately restored together.
- The thirty-seven-node Advertisement surface is not part of this release line; it stays on the `codex/advertisement-workflow` branch. Restoring any of its ids here means re-running the example-corpus and registry gates.
- Do not bundle model weights or generated tensor dumps. The NVFP4 bridge remains source code in `nodes.py`.

## Repository Preflight

1. Run `git rev-parse --show-toplevel` and confirm it resolves to this package directory, not the parent ComfyUI checkout.
2. Confirm `origin` is `https://github.com/exportAnything/ComfyUI-DiffusionGemmaPromptBuilder` and that the branch is based on the public repository history.
3. Confirm the worktree is clean and the intended release commit is pushed.
4. Confirm the repository URLs in `pyproject.toml` are current.
5. Keep `[tool.comfy].PublisherId` exactly `exportanything`; this is the immutable Registry id, while `exportAnything` is its display name.
6. Confirm `project.version` is newer than the latest Registry version. Versions `0.1.0` and `0.2.0` are already published, so this release is `0.3.0`.
7. Confirm `requires-comfyui = ">=0.30.1"` and record ComfyUI `0.30.1` as the tested baseline. The Registry field is a compatibility range, not a test-report field.
8. Confirm `LICENSE` and the Python copyright headers match the intended release policy.

## Automated Gates

Run the same three gates enforced by `.github/workflows/ci.yml`:

```text
python scripts/run_unit_tests.py
python scripts/smoke_prompt_builder.py
node --check web/js/model_loader.js
node --test tests/*.mjs
```

- The unit suite must validate the exact fifty-node surface, the dedicated target-node boundaries, both bundled SplatStage schemas, and the retained reframe helpers.
- The readiness/schema smoke must finish with `Prompt Builder readiness/schema smoke passed`.
- The JavaScript suite must exercise the shipped `model_loader.js`. No test may import the retired `ltx_reframe_layout.js`.
- The default release suite validates checked-in artifacts only. Set `DG_VERIFY_DEPLOYED_V5_ARTIFACTS=1` solely when intentionally auditing the superseded, mutable V5 Desktop and ComfyUI copies; divergence there is deployment evidence to reconcile, not a hermetic release gate.
- Require all three CI jobs to pass on the release commit.

## Manual Runtime Gates

1. Run the NVFP4 proof gate on a CUDA workstation with the real model:

   ```text
   python proof_gates.py --model-path C:\ComfyUI\models\LLM\diffusiongemma-26B-A4B-it-NVFP4
   ```

2. Fresh-install the repository in a clean ComfyUI `0.30.1` custom-nodes folder and confirm the Director core still imports without regression. On ComfyUI `>=0.33.1`, confirm all fifty nodes appear, with the eleven Film Director and Video Studio nodes under the single `prompt/diffusiongemma/video-studio` menu.
3. Copy `examples/assets/character_motion_transfer` to `ComfyUI/input/character_motion_transfer` and load `examples/07_ltx23_character_motion_transfer.json`.
4. Load the MiniMax H3 T2VA and Ref2VA examples and confirm the Generation Gate blocks invalid or empty prompt packets.
5. Load `examples/15_minimax_h3_ref2va_music_video_v6.json`, replace both unbundled identity-image choices, and verify the default ACE source remains lazy with a blank upload. Exercise Upload song, Natural, Dance, Lyrics, and optional relay as separate branch tests; do not infer a successful media render from graph validation alone.
6. Load a Ref2VA graph saved before the task control existed, where the target profile carries twelve saved widget values, and confirm the frontend migration inserts `ref2va_task` set to `standard`, keeps the earlier values, and preserves the prior shot-count override.
7. Treat longer experimental SplatStage and reframe workflows as separate opt-in validation, not as evidence for the stable Director compatibility promise.

## Files Tracked on GitHub

- Package entry point and source: `__init__.py`, `nodes.py`, `audio_production_nodes.py`, `production_planning_nodes.py`, `timed_lyrics_nodes.py`, `music_director.py`, `video_studio_audio.py`, `video_studio_director.py`, `video_studio_range.py`, `video_studio_sequence.py`, `diffusion_prefix.py`, `director_cache.py`, `grounding_guard.py`, `grounding_telemetry.py`, `ltx25_contract.py`, `ltx_reframe.py`, `proof_gates.py`
- Metadata and policy: `README.md`, `LICENSE`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `.comfyignore`, this checklist
- Runtime contracts: `schemas/`, `web/`, `scripts/`
- Verification: `tests/`, `.github/workflows/ci.yml`
- Publishing: `.github/workflows/publish_action.yml`
- Documentation, current examples, workflow migrations, offline benchmarks, and GitHub demo assets: `docs/`, `examples/`, `tools/`, `benchmarks/`

## Registry Archive

- Keep `.github/`, `docs/`, `tests/`, `tools/`, `benchmarks/`, runtime artifacts, caches, temporary files, and large demo video/GIF files out of the Registry archive through `.comfyignore`.
- Confirm both SplatStage schemas remain in the Registry archive because the experimental planners load them at runtime.
- Inspect the archive before publishing and confirm it contains no model weights, migration-only local paths, logs, caches, or generated outputs.
- Publish only after the GitHub release commit and version metadata agree.
