# GitHub Release Checklist

Use this checklist before pushing the node pack to a standalone GitHub repo.

## Package Scope

- Exported DiffusionGemma nodes are limited to the nodes used by `examples/07_ltx23_character_motion_transfer.json`.
- The example assets under `examples/assets/character_motion_transfer` are intended to ship with the repo.
- The NVFP4 bridge is source code inside `nodes.py`; do not bundle model weights or generated tensor dumps.

## Before Upload

1. Confirm the GitHub repo URL in `pyproject.toml`.
2. Confirm the Comfy Registry publisher id in `pyproject.toml` if you plan to publish through the Registry.
3. Confirm `LICENSE` and the Python copyright headers still match the intended copyright holder and release policy.
4. Run `C:\ComfyUI\.venv\Scripts\python.exe scripts\smoke_prompt_builder.py`.
5. Run `C:\ComfyUI\.venv\Scripts\python.exe proof_gates.py --model-path C:\ComfyUI\models\LLM\diffusiongemma-26B-A4B-it-NVFP4`.
6. Fresh-install the repo in a clean ComfyUI custom-nodes folder and confirm the five nodes appear.
7. Copy `examples/assets/character_motion_transfer` to `ComfyUI/input/character_motion_transfer` and load the example workflow.
8. Confirm `.comfyignore` excludes `*.mp4` and `*.gif` before publishing to the Comfy Registry.

## Files To Include

- `__init__.py`
- `nodes.py`
- `proof_gates.py`
- `README.md`
- `requirements.txt`
- `pyproject.toml`
- `.gitignore`
- `.comfyignore`
- `.github/workflows/publish_action.yml`
- `web/`
- `schemas/`
- `scripts/`
- `examples/07_ltx23_character_motion_transfer.json`
- `examples/README.md`
- `examples/assets/character_motion_transfer/`
