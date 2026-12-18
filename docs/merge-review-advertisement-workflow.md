# Merge review: Advertisement workflow and MiniMax H3 redesign

## Scope and recommendation

This review is based on the checked-out node schemas, their tests, the packaged GUI/API workflows, the current README and redesign notes, and the Film Director corpus. It does not use Git history. The baseline-to-current input-order comparison reported for this review found 43 classes versus 38, no removals, five added classes (four product nodes plus an internal logits processor), and one existing class with a changed widget position: `DiffusionGemmaMiniMaxH3TargetProfile`. The CI result and host-version comparison below are the results reported for commit `2a4657a`.

CI is green: 1,178 unit tests ran, with 100 skipped; schema readiness and JavaScript checks passed. The reported count difference is explained by the private SplatStage audio suite, represented by one module skip in CI, and five additional environment-only skips. The same test IDs and outcomes were reported on the local host and on the pinned ComfyUI v0.33.1 / comfy-kitchen 0.2.31 runner, so the tag pin is supported by this run.

The corrected Ref2VA positional migration is shipped below. The Advertisement surface remains at 37 registered nodes, and the source comparison found no Advertisement input reordering. Upload/song inputs also retain their prior order.

## Node input contracts and saved-graph behavior

ComfyUI restores `widgets_values` by position. The orders below are the order returned by the node schemas, not alphabetical order. Named API inputs are not positional.

| Node or surface | Previous order / contract | Current order / contract | Effect on an older saved graph |
| --- | --- | --- | --- |
| `DiffusionGemmaMiniMaxH3TargetProfile` serialized widgets | `generation_mode`, `target_duration_seconds`, `audio_mode`, `audio_guidance`, `shot_count`, `custom_shot_count`, `dialogue_mode`, `dialogue_line_count`, `dialogue_guidance`, `negative_prompt_mode`, `negative_prompt_guidance`, `shot_count_override` | The same first eleven, then `ref2va_task`, then `shot_count_override` | A legacy 12-value graph with a non-task value in slot 12 is migrated on configure: the frontend inserts `standard` at slot 12 and moves the old value into slot 13. Thus an old `shot_count_override=9` stays 9. The migration fixture and JavaScript regression exercise this exact layout. Current task values (`standard`, `character_swap`, `face_swap`, `custom`) are left alone. |
| `DiffusionGemmaMiniMaxH3ImageTargetProfile` | Class absent at `431f396`; no old graph can contain it. | New required widgets: `image_task`, `edit_type`, `transfer_scope` | Additive class with no legacy widget values to shift. A packaged example remains a useful follow-up, not a migration requirement. |
| `DiffusionGemmaCoTGenerator` | Identical input contract at `431f396` and now; `h3_reference_policy` already existed. | Unchanged | No saved-graph impact. |
| `DiffusionGemmaH3ReferenceContext` | Identical input contract at `431f396` and now. | Unchanged | No saved-graph impact. |
| `VideoStudioFilmDirector` | No prior node contract; this is a new node. | Required: `project_json`, `audio_descriptor_path`, `duration_seconds`, `seed`, `output_directory`. | No old widget values can shift because the node is new. The host compiles the final H3 text; DiffusionGemma returns shot directions. |
| `DiffusionGemmaUploadSong` and `DiffusionGemmaSongSourceRouter` | Input orders unchanged in the baseline-to-current comparison. | Upload: `audio_file`. Router required: `source_mode`, `uploaded_expected_bpm`, `uploaded_lyrics`; optional: `generated_candidate_count`, `generated_expected_bpm`, `generated_lyrics`, `generated_duration_seconds`, `generated_candidate_1`–`generated_candidate_4`, `uploaded_audio`, `uploaded_duration_seconds`, `uploaded_waveform_sha256`, `uploaded_status`, `uploaded_ready`. | No positional migration. Upload remains lazy; selecting Upload song shares QC, hash-lock, excerpt, H3-conditioning, and final-mix stages. |
| Advertisement surface | Existing 37-node surface. | No existing Advertisement input order changed in the source comparison; V2 and supplied-treatment classes retain their versioned contracts. | No saved-graph positional impact. GUI examples 16, 17, and 18 cover campaign, soundtrack, planning, relay, finishing, and treatment paths; API companions use named inputs. |

### Shipped workflow task values

- `examples/09_minimax_h3_t2va_director.json` selects T2VA and `ref2va_task=standard`.
- `examples/10_minimax_h3_ref2va_director.json` and `examples/12_minimax_h3_ref2va_grounding_guard_drop_in.json` select Ref2VA and `ref2va_task=standard`.
- Advertisement GUI examples 16 and 17 serialize `ref2va_task=standard` after the eleven legacy required controls and preserve `shot_count_override` in the next slot. Their API companions use the named `ref2va_task` input.
- No shipped GUI or API example uses the new `DiffusionGemmaMiniMaxH3ImageTargetProfile`; an example is a useful product-coverage follow-up.
- The shipped examples select the generation mode and the Ref2VA transfer task separately. The former chooses T2VA, FL2VA, or Ref2VA; the latter selects standard, character swap, face swap, or custom transfer behavior within Ref2VA.

The Video Studio boundary is documented in both [Video Studio Director](VideoStudio_Director.md) and [Video Studio sequence](VideoStudio_sequence.md): the model authors shot directions, the host compiles the native prompt, and the sequence planner receives the compiled result. The production Film Director calls the shared `_json_response` helper, which permits one initial plan call and one focused repair. Its tests cover that helper's two-attempt behavior on the screenplay-arc path; the Film Director cache test stubs the helper, so a Film-Director-specific repair test would make this contract more direct.

The browser migration uses the repository corpus fixture `benchmarks/minimax_h3_film_director_v1/fixtures/legacy_ref2va_target_profile_widgets.json`. It covers the 12-value legacy workflow, inserts `ref2va_task=standard`, and preserves the numeric override. The changelog and profile docs now describe that automatic migration; the README no longer asks users to manually inspect an old graph for this known layout.

## Documentation drift addressed

- The README now reports 87 registered node types: 50 non-Advertisement nodes and 37 Advertisement nodes. Its prior 72 / 35 + 37 count was stale.
- The Unreleased changelog was reduced to a curated release summary and now describes the shipped twelve-value migration.
- The README and redesign guide list the current profile controls and automatic legacy migration. The Image profile is correctly described as new in this branch.
- The Film Director section continues to state that the model authors directions while the host compiles the final six-section prompt.
- The SoloSpec note now matches NVIDIA's current card: the adapter is evaluated on text, and the published NVFP4 serving recipe uses SGLang on Linux ARM64 GB200. That does not establish an in-process multimodal ComfyUI path. See the [NVIDIA model card](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec).

## Ranked remaining efficiency and correctness work

1. **P1 — Add a packaged H3 Image example.** The new profile has three explicit controls but no shipped GUI/API example. Include edit and text-to-image cases, plus character/face-swap examples, to make the new product path reviewable like video prompting.
2. **P2 — Break down model time before optimizing the runtime.** The measured Film Director pilot used one model call, no repair, and recorded 130.458 seconds in the node against 133.085 seconds for the queue. The plan was not approved or rendered. This shows time is spent inside the node but does not separate model load, prompt processing, token generation, validation, and cleanup. Add stage timings before choosing a caching or decode optimization; do not compare against the old path until a baseline corpus exists.
3. **P2 — Broaden real first-pass measurements.** The corpus has one real golden plan and four deterministic adversarial fixtures. Its measured acceptance and repair rates therefore describe one pilot, not a general success rate across T2VA, FL2VA, multi-reference Ref2VA, H3 Image edits, character swaps, face swaps, and custom transfers. Add representative real model responses and report results per task.
4. **P3 — Separate plan validity from rendered-media quality.** The golden pilot is unapproved and has no video render. The Advertisement workflow correctly requires evidence for performer/product identity, copy legibility, sync, and technical integrity, but automated schema and queue checks cannot establish those visual qualities. Keep review-draft labeling until actual render evidence is approved.
5. **P3 — Treat SoloSpec as a research option, not a near-term speed switch.** The adapter's current documentation is text-focused and its serving recipe is a separate SGLang deployment. An in-process multimodal integration and prompt-parity measurement would be required before using it in this node path.

## Verification record

The required full discovery completed with `C:\ComfyUI\.venv\Scripts\python.exe scripts\run_unit_tests.py`: 1,208 tests ran in 110.465 seconds, `OK`, with 95 skipped. `node --test tests/*.mjs` reported 2 tests passed, 0 failed. The requested CI comparison is the user-reported run at `2a4657a`. No CI settings, test stubs, runner, or Git state were changed; the browser migration regression was added without removing or weakening existing assertions.
