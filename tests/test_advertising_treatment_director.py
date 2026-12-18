from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import advertising_treatment_director_nodes as director
from advertising_treatment_nodes import build_advertisement_treatment_source_contract


def _source() -> dict:
    raw = """Brand: SOLV\u00c9RA
Campaign: KAWAII IS POWER

Create a 15-second vertical 9:16 advertisement at 24 fps.

0-7.5s - Arrival
An anime fashion heroine strides through a graphic pink city. Text slams in: \"CUTE IS BOLD\". Add \"BE BOLD\", \"OWN YOUR STYLE\", \"KAWAII IS POWER\", and \"MOVE WITH CONFIDENCE\".

7.5-15s - Finale
Hard cut to white, then the heroine lands in a blue campaign world. Show \"SOLV\u00c9RA\", \"FEARLESSLY YOU\", \"CUTE IS POWER\", and \"OUT NOW\". Repeat \"CUTE IS BOLD\" as a separately timed source cue. Hold the final frame for 0.2s.

MUSIC:
150 BPM punchy electro-pop instrumental.

AVOID:
Unlicensed dialogue and invented lyrics.
"""
    return build_advertisement_treatment_source_contract(raw)

def _candidate(source: dict) -> dict:
    sections = source["timeline"]["sections"]
    cue_by_section: dict[str, list[dict]] = {}
    for cue in source["copy"]["cues"]:
        if cue["source_section_id"]:
            cue_by_section.setdefault(cue["source_section_id"], []).append(cue)
    segments = []
    for index, section in enumerate(sections, start=1):
        copy_cues = []
        for cue in cue_by_section.get(section["segment_id"], []):
            start = cue["start_frame"] if cue["start_frame"] is not None else section["start_frame"]
            end = cue["end_frame_exclusive"] if cue["end_frame_exclusive"] is not None else section["end_frame_exclusive"]
            copy_cues.append(
                {
                    "source_copy_cue_id": cue["cue_id"],
                    "text": cue["text"],
                    "language": cue["language_candidate"],
                    "animation": "slam",
                    "start_frame": int(start),
                    "end_frame_exclusive": int(end),
                    "style": "Bold campaign typography with source-derived palette and graphic placement.",
                }
            )
        body = section["source_body"].strip() or section["title"]
        segments.append(
            {
                "index": index,
                "start_frame": section["start_frame"],
                "end_frame_exclusive": section["end_frame_exclusive"],
                "title": section["title"],
                "look_id": f"source-authorized-look-{index}",
                "visual_action": body[:1800],
                "camera": "A precisely specified stabilized medium-wide camera makes a fast clockwise orbit with deliberate roll and energetic parallax, then settles on the subject.",
                "environment": "Graphic anime-fashion campaign world with source-authored color changes and clean compositional layers.",
                "foreground_motion": "The heroine, wardrobe accents, and graphic foreground shapes move sharply on the beat.",
                "background_motion": "Layered campaign scenery counter-moves with controlled depth and rhythmic parallax.",
                "boundary_mode": "project_start" if index == 1 else "hard_cut",
                "copy_cues": copy_cues,
                "audio_cues": [],
            }
        )
    holds = source["frame_quantization"]["hold_cues"]
    final_hold = holds[-1]["snapped_frame_count"] if holds else 0
    return {
        "schema": "diffusiongemma.advertisement_treatment",
        "version": 1,
        "source_raw_prompt_sha256": source["raw_prompt_sha256"],
        "source_contract_sha256": source["source_contract_sha256"],
        "campaign": {
            "brand_name": "SOLVÉRA",
            "campaign_name": "Cute Is Bold",
            "audience": "Fashion-forward young adults who enjoy high-energy anime styling.",
            "objective": "Make SOLVÉRA feel fearless, playful, fashionable, and instantly recognizable.",
            "theme": "Cute styling becomes a confident act of bold self-expression.",
            "style": "Polished cel-shaded anime fashion commercial with saturated pink, electric blue, graphic panels, decisive cuts, and energetic motion design.",
        },
        "master": {
            "duration_seconds": source["format"]["duration_seconds"],
            "fps": 24,
            "aspect_ratio": source["format"]["aspect_ratio"],
            "total_frames": source["format"]["total_frames"],
        },
        "subject_authorities": [
            {
                "subject_tag": "<Subject 1>",
                "kind": "performer",
                "description": "The same anime fashion heroine with stable facial structure, eye design, hair identity, body proportions, and expressive confidence across all campaign looks.",
                "retention": "Preserve the heroine's face, eyes, hair identity, anatomy, body proportions, and distinguishing design while allowing only source-authorized outfit changes.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 1>", "<Picture 2>"],
            },
            {
                "subject_tag": "<Subject 2>",
                "kind": "fashion_collection",
                "description": "The SOLVÉRA fashion collection's coordinated outfit silhouettes, materials, color blocking, accessories, graphic motifs, and campaign design language.",
                "retention": "Preserve the authorized collection silhouettes, material cues, signature accessories, palette relationships, and brand design vocabulary.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 3>"],
            },
        ],
        "asset_prompts": {
            "picture_1": "Clean full-body primary identity sheet of the SOLVÉRA anime heroine in her opening pink fashion look, neutral studio presentation, exact face and hair authority.",
            "picture_2": "Contact sheet of the same SOLVÉRA heroine in all source-authorized outfits, consistent face, hair, anatomy, and proportions, orthographic readable views.",
            "picture_3": "SOLVÉRA fashion collection contact sheet showing the campaign's exact outfits, accessories, materials, color blocking, and graphic motifs without a different model identity.",
        },
        "segments": segments,
        "soundtrack": {
            "content_mode": "instrumental",
            "genre_style": "Punchy Japanese electro-pop fashion-commercial score",
            "mood": "Cute, fearless, glossy, kinetic, and playful",
            "instrumentation": "Hard electronic drums, bright synth bass, sparkling leads, bell hit, footstep accents, and sharp edit impacts",
            "bpm": 150,
            "time_signature": "4",
            "language": "instrumental",
            "lyrics": "",
            "arrangement_notes": "Follow every authored source music cue, including the full stop, isolated bell and footsteps, and exact beat return.",
            "do_not_sound_like": "Generic nightclub EDM, dark techno, slow cinematic trailer music",
        },
        "finishing": {
            "palette": {"background": "#FF4FA3", "brand": "#FFFFFF", "accent": "#2C7BFF"},
            "retain_generated_tail": True,
            "final_hold_frames": final_hold,
            "unsupported_effects": [],
        },
        "negative_prompt": "identity drift, face changes, anatomy distortion, masculine facial drift, unreadable generated typography, misspelled logos, muddy colors, accidental continuity dissolves, low-energy camera",
        "ready": True,
    }


def _assets() -> dict:
    rows = []
    for index, role in enumerate(("performer_primary", "performer_looks", "campaign_collection"), start=1):
        rows.append(
            {
                "picture_tag": f"<Picture {index}>",
                "role": role,
                "sha256": f"{index}" * 64,
            }
        )
    return {"schema": "diffusiongemma.advertisement_treatment_assets", "version": 1, "assets": rows, "ready": True}


class TreatmentDirectorTests(unittest.TestCase):
    def test_treatment_extractor_recovers_complete_embedded_object(self) -> None:
        payload = {"schema": "example", "nested": {"value": "kept"}}
        raw = (
            "<think>unfinished transport wrapper\n"
            + json.dumps(payload)
            + "\nA trailing note with an unrelated {brace} must not consume the object."
        )
        self.assertEqual(director._extract_treatment_object(raw), payload)

    def test_generic_asset_prep_keeps_picture_3_free_of_product_semantics(self) -> None:
        import torch

        images = [
            torch.full((1, 32, 24, 3), value, dtype=torch.float32)
            for value in (0.1, 0.5, 0.9)
        ]
        result = director.DiffusionGemmaAdvertisementTreatmentAssetPrepV1().prepare(
            images[0], images[1], images[2], 256, 256, 1.0, 0.6, 0.5
        )
        manifest = json.loads(result[7])
        self.assertEqual(
            [row["role"] for row in manifest["assets"]],
            ["primary_subject", "same_subject_look_sheet", "campaign_asset"],
        )
        self.assertNotIn("product", result[7].casefold())
        self.assertEqual(tuple(result[6].shape), (3, 256, 256, 3))
        self.assertIs(result[-1], True)

    def test_solvera_treatment_binds_exact_timeline_copy_and_native_h3_contract(self) -> None:
        source = _source()
        candidate = _candidate(source)
        self.assertEqual(director.treatment_errors(candidate, source), [])
        prompt, manifest = director.compile_h3_prompt(candidate)
        self.assertNotIn("Orbiting", candidate["negative_prompt"])
        self.assertIn("<Subject 2>", prompt)
        self.assertNotIn("SOLVÉRA", prompt.split("detailed_description:\n", 1)[1])
        reasons = director._minimax_h3_prompt_validation_reasons(
            prompt,
            candidate["master"]["duration_seconds"],
            source["raw_prompt"],
            "auto_scene_audio",
            0,
            "ref2va",
            manifest,
            str(len(candidate["segments"])),
            "off",
            0,
            "",
            2,
        )
        self.assertEqual(reasons, [])

    def test_host_compiler_carries_unusual_camera_paths_and_final_hold(self) -> None:
        source = _source()
        candidate = _candidate(source)
        candidate["segments"][0]["camera"] = (
            "An 18 mm lens rushes directly through oversized foreground accessories "
            "toward her eyes, then stops without changing the authored action."
        )
        candidate["segments"][-1]["visual_action"] = (
            "The heroine completes the confident closing pose while the tiny heart pops."
        )

        prompt, manifest = director.compile_h3_prompt(candidate)

        self.assertIn(
            "The camera follows this explicit treatment-authored choreography: "
            "An 18 mm lens rushes directly through oversized foreground accessories",
            prompt,
        )
        self.assertIn(
            "The final frame holds on the completed closing composition as a static held frame "
            f"for exactly {candidate['finishing']['final_hold_frames']} frames.",
            prompt,
        )
        reasons = director._minimax_h3_prompt_validation_reasons(
            prompt,
            candidate["master"]["duration_seconds"],
            source["raw_prompt"],
            "auto_scene_audio",
            0,
            "ref2va",
            manifest,
            str(len(candidate["segments"])),
            "off",
            0,
            "",
            2,
        )
        self.assertNotIn("minimax_h3_shot_camera_unspecified", reasons)
        self.assertNotIn("minimax_h3_requested_final_hold_missing", reasons)
        self.assertEqual(reasons, [])

    def test_treatment_rejects_rewritten_copy_and_timing_drift(self) -> None:
        source = _source()
        candidate = _candidate(source)
        candidate["segments"][0]["end_frame_exclusive"] -= 1
        if candidate["segments"][0]["copy_cues"]:
            candidate["segments"][0]["copy_cues"][0]["text"] += " rewritten"
        errors = director.treatment_errors(candidate, source)
        self.assertTrue(any("immutable supplied section" in error for error in errors))
        self.assertTrue(
            any("byte-for-byte" in error for error in errors)
            or not candidate["segments"][0]["copy_cues"]
        )

    def test_empty_negative_prompt_is_a_schema_error(self) -> None:
        source = _source()
        candidate = _candidate(source)
        candidate["negative_prompt"] = ""
        errors = director.treatment_errors(candidate, source)
        self.assertTrue(
            any("negative_prompt" in error and "non-empty" in error for error in errors),
            errors,
        )

    def test_director_host_binds_hashes_and_compiles_without_a_second_model_call(self) -> None:
        source = _source()
        candidate = _candidate(source)
        calls = []

        def fake_run(*args, **kwargs):
            calls.append((args, kwargs))
            unbound = dict(candidate)
            unbound["source_raw_prompt_sha256"] = "0" * 64
            unbound["source_contract_sha256"] = "0" * 64
            unbound["campaign"]["brand_name"] = "rewritten brand"
            unbound["campaign"]["campaign_name"] = "rewritten campaign"
            for segment in unbound["segments"]:
                segment["title"] = "rewritten title"
                for cue in segment["copy_cues"]:
                    cue.pop("style", None)
                    cue["language"] = "rewritten"
                    cue["start_frame"] += 1
                    cue["end_frame_exclusive"] -= 1
            # Duplicate source wording must not let the model collapse two
            # separately timed copy authorities into one rendered cue.
            for segment in unbound["segments"]:
                segment["copy_cues"] = [
                    cue
                    for cue in segment["copy_cues"]
                    if cue["source_copy_cue_id"] != "copy_10"
                ]
            unbound["soundtrack"].pop("do_not_sound_like", None)
            unbound["soundtrack"]["bpm"] = 123
            unbound["subject_authorities"][0]["subject_tag"] = "<Subject 2>"
            unbound["subject_authorities"][0]["kind"] = "campaign_object"
            unbound["subject_authorities"][0]["picture_tags"] = ["<Picture 3>"]
            unbound["subject_authorities"][1]["subject_tag"] = "<Subject 1>"
            unbound["subject_authorities"][1]["picture_tags"] = ["<Picture 1>"]
            unbound["finishing"]["palette"] = {
                name: color.casefold()
                for name, color in unbound["finishing"]["palette"].items()
            }
            # Keep the candidate schema-valid while testing host binding of the
            # source hashes and authored authorities.
            unbound["negative_prompt"] = "rewritten negative prompt"
            return json.dumps(unbound, ensure_ascii=False)

        prior_run_backend = director._run_treatment_backend
        prior_maybe_unload = director._maybe_unload
        director._run_treatment_backend = fake_run
        director._maybe_unload = lambda config: None
        try:
            model = director.RuntimeConfig(
                model_path="test",
                backend="gguf_subprocess",
                dtype="auto",
                quantization="none",
                local_files_only=True,
                unload_policy="keep_loaded",
                max_memory_gb=1.0,
                cli_path="test",
            )
            result = director.DiffusionGemmaAdvertisementTreatmentDirectorV1().direct(
                model,
                json.dumps(source, ensure_ascii=False),
                json.dumps(_assets()),
                None,
                42,
                0.35,
                4096,
                "off",
            )["result"]
        finally:
            director._run_treatment_backend = prior_run_backend
            director._maybe_unload = prior_maybe_unload
        compiled = json.loads(result[0])
        self.assertEqual(compiled["source_raw_prompt_sha256"], source["raw_prompt_sha256"])
        self.assertEqual(compiled["source_contract_sha256"], source["source_contract_sha256"])
        self.assertEqual(compiled["campaign"]["brand_name"], "SOLVÉRA")
        self.assertEqual(compiled["campaign"]["campaign_name"], "KAWAII IS POWER")
        self.assertEqual(
            [segment["title"] for segment in compiled["segments"]],
            [section["title"] for section in source["timeline"]["sections"]],
        )
        self.assertEqual(compiled["subject_authorities"][0]["subject_tag"], "<Subject 1>")
        self.assertEqual(compiled["subject_authorities"][0]["kind"], "performer")
        self.assertEqual(
            compiled["subject_authorities"][0]["picture_tags"],
            ["<Picture 1>", "<Picture 2>"],
        )
        self.assertEqual(compiled["subject_authorities"][1]["subject_tag"], "<Subject 2>")
        self.assertEqual(compiled["subject_authorities"][1]["picture_tags"], ["<Picture 3>"])
        self.assertEqual(compiled["soundtrack"]["bpm"], 150)
        self.assertTrue(compiled["negative_prompt"])
        self.assertTrue(
            all(
                re.fullmatch(r"#[0-9A-F]{6}", color)
                for color in compiled["finishing"]["palette"].values()
            )
        )
        compiled_cues = [
            cue
            for segment in compiled["segments"]
            for cue in segment["copy_cues"]
        ]
        self.assertTrue(compiled_cues)
        compiled_cues_by_id = {
            cue["source_copy_cue_id"]: cue for cue in compiled_cues
        }
        source_cues_by_id = {cue["cue_id"]: cue for cue in source["copy"]["cues"]}
        for cue_id, cue in compiled_cues_by_id.items():
            source_cue = source_cues_by_id[cue_id]
            self.assertEqual(cue["language"], source_cue["language_candidate"])
            self.assertEqual(cue["start_frame"], source_cue["start_frame"])
            self.assertEqual(
                cue["end_frame_exclusive"], source_cue["end_frame_exclusive"]
            )
        self.assertIn("copy_10", {cue["source_copy_cue_id"] for cue in compiled_cues})
        restored_copy_10 = next(
            cue for cue in compiled_cues if cue["source_copy_cue_id"] == "copy_10"
        )
        source_copy_10 = next(
            cue for cue in source["copy"]["cues"] if cue["cue_id"] == "copy_10"
        )
        self.assertEqual(restored_copy_10["text"], source_copy_10["text"])
        self.assertEqual(
            (restored_copy_10["start_frame"], restored_copy_10["end_frame_exclusive"]),
            (source_copy_10["start_frame"], source_copy_10["end_frame_exclusive"]),
        )
        self.assertTrue(all(cue["style"] for cue in compiled_cues))
        self.assertTrue(
            all("Treatment palette:" in cue["style"] for cue in compiled_cues)
        )
        self.assertIn(
            source["avoid"]["directives"][0],
            compiled["soundtrack"]["do_not_sound_like"],
        )
        self.assertIs(result[-1], True)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
