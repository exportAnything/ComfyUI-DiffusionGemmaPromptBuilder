# MiniMax H3 Film Director Corpus v1

This corpus records the successful three-shot lantern pilot and four offline
failure cases that exercise the Film Director boundary and H3 Ref2VA contract.
The golden fixture contains the exact three compiled six-section prompts,
sanitized brief and reference identity, pilot timings, and source artifact
hashes. It omits local file paths and checkpoint file listings.

The adversarial fixtures cover:

- The model writing the six native H3 sections itself. The Film Director must
  reject those directions; the host compiles the six sections.
- A response with fewer shots than the supplied three slots.
- A Ref2VA prompt defining more subjects than the reference contract and
  leaving one defined subject unused.
- Guard-off dispatch leaking null `backend_options` or `backend_results` into
  the legacy call.

The compatibility fixture `fixtures/legacy_ref2va_target_profile_widgets.json`
contains a saved 12-value Ref2VA Target Profile with `shot_count_override=9`.
The browser migration test consumes that fixture and verifies the load yields
the current fifteen-value order: `ref2va_task=standard`, the two other new inputs
left at their defaults, and the saved override still on `shot_count_override`. It
is a saved-graph compatibility case, not an additional measured model plan.

Run the offline contract checks with the normal unittest discovery. To emit the
pilot measurement report next to the checkpoint directory, run:

```powershell
python tools/measure_minimax_h3_film_director.py `
  --pilot-report "C:\ComfyUI\app\output\video_studio\diffusiongemma-h3-pilot-20261217\pilot_run_report.json" `
  --failed-plan "C:\ComfyUI\app\output\video_studio\diffusiongemma-h3-pilot-20261217\director\film_directors\08b5485d33bd1135aefb411e7c9f8a394375b2331c1fcf0534f52a0705d65ef1\failed_film_plan.json"
```

The command verifies the saved report, successful plan, failed-plan provenance,
and corpus identity before writing
`minimax_h3_film_director_measurement_v1.json` alongside the model checkpoint
directory. It does not load or call the model. The acceptance and repair rates
are based on one plan-only pilot, so they are a first runtime data point rather
than a stable estimate. There is no old-path comparison in this version.
