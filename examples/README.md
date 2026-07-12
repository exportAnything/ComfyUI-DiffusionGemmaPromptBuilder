# DiffusionGemma Example Workflow

This package ships one release workflow:

```text
07_ltx23_character_motion_transfer.json
```

It demonstrates LTX 2.3 character motion transfer with:

- a reference image for character identity and appearance
- a source video for pose, action, timing, camera choreography, depth, composition, Canny/edge layout, and scene geometry
- DiffusionGemma prompt synthesis through `image_identity_video_control`
- Canny, Depth, and DWPose control branches for comparison

The workflow uses exactly these DiffusionGemma nodes:

- `DiffusionGemmaModelLoader`
- `DiffusionGemmaContextHub`
- `DiffusionGemmaTargetProfile`
- `DiffusionGemmaCoTGenerator`
- `DiffusionGemmaJSONSplitter`

Bundled media lives under:

```text
examples/assets/character_motion_transfer
```

Before running the workflow, copy that folder to:

```text
ComfyUI/input/character_motion_transfer
```

Expected workflow inputs after copy:

```text
character_motion_transfer/character_reference.png
character_motion_transfer/motion_control_video.mp4
```

Included demo output:

```text
examples/assets/character_motion_transfer/diffusiongemma_ltx_character_demo.mp4
```

Wire downstream generation nodes from the JSON Splitter outputs only when `ready_for_generation=true`.
