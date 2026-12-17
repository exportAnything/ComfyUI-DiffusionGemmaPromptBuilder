from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]


def load_nodes_module():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    package_name = f"diffusiongemma_h3_redesign_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        package_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load DiffusionGemma Prompt Builder")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    nodes = sys.modules[f"{package_name}.nodes"]
    return nodes, importlib.import_module(f"{package_name}.video_studio_director")


class MiniMaxH3RedesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes, cls.video_director = load_nodes_module()

    def test_fl2va_checks_ordered_endpoint_alignment_and_duration(self):
        prompt = (
            "How the reference pictures align with the target video — Picture 1 aligns with the 0.00-second mark of the target video; "
            "Picture 2 aligns with the 8.00-second mark of the target video.\n\n"
            "integrated_multimodal_description: [Shot 1] A continuous camera move carries the subject from the supplied opening image to the exact ending image.\n\n"
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        )
        self.assertEqual(
            self.nodes._minimax_h3_prompt_validation_reasons(
                prompt, 8.0, audio_mode="visual_only", minimax_h3_mode="fl2va"
            ),
            [],
        )
        wrong_duration = prompt.replace("8.00-second", "7.00-second")
        self.assertIn(
            "minimax_h3_fl2va_endpoint_duration_mismatch",
            self.nodes._minimax_h3_prompt_validation_reasons(
                wrong_duration, 8.0, audio_mode="visual_only", minimax_h3_mode="fl2va"
            ),
        )

    def test_fl2va_context_requires_two_ordered_images(self):
        context = self.nodes.GemmaContext(
            images=torch.zeros((2, 16, 16, 3)),
            source="image",
            media_metadata={"source": "image", "minimax_h3_frame_mode": "fl2va"},
        )
        result = self.nodes._context_with_minimax_h3_fl2va_context(context)
        self.assertEqual(result.media_metadata["minimax_h3_mode"], "fl2va")
        self.assertIn("opening-frame anchor", result.media_metadata["image_roles"][0])
        self.assertIn("ending-frame anchor", result.media_metadata["image_roles"][1])
        with self.assertRaisesRegex(ValueError, "requires exactly two"):
            self.nodes._context_with_minimax_h3_fl2va_context(
                self.nodes.GemmaContext(
                    images=torch.zeros((1, 16, 16, 3)),
                    media_metadata={"minimax_h3_frame_mode": "fl2va"},
                )
            )

    def test_ref2va_custom_transfer_scope_reaches_the_prompt_contract(self):
        profile = self.nodes.DiffusionGemmaMiniMaxH3TargetProfile()
        config, _serialized = profile.build(
            generation_mode="ref2va",
            target_duration_seconds=8,
            audio_mode="auto_scene_audio",
            audio_guidance="",
            shot_count="auto",
            custom_shot_count=12,
            dialogue_mode="auto",
            dialogue_line_count=2,
            dialogue_guidance="",
            negative_prompt_mode="empty",
            negative_prompt_guidance="",
            ref2va_task="custom",
            transfer_scope="Face only; keep target hair and wardrobe.",
        )
        self.assertEqual(config.minimax_h3_ref2va_task, "custom")
        self.assertEqual(config.minimax_h3_transfer_scope, "Face only; keep target hair and wardrobe")
        metadata = {
            "source": "image",
            "minimax_h3_ref2va_task": "custom",
            "minimax_h3_transfer_scope": config.minimax_h3_transfer_scope,
            "minimax_h3_reference_manifest": "<Picture 1>: target identity.\n<Picture 2>: face donor.",
        }
        model_prompt = self.nodes._build_model_prompt(
            user_prompt="Transfer the donor's face to the target.",
            master_prompt=self.nodes.DEFAULT_MASTER_PROMPT,
            target_profile="minimax_h3",
            media_metadata=metadata,
            target_duration_seconds=8,
            minimax_h3_mode="ref2va",
            minimax_h3_reference_manifest=metadata["minimax_h3_reference_manifest"],
            native_h3_output=True,
        )
        self.assertIn("CUSTOM REF2VA TRANSFER", model_prompt)
        self.assertIn("Face only; keep target hair and wardrobe", model_prompt)

    def test_subjective_h3_findings_do_not_block_native_bounded_readiness(self):
        context = self.nodes.GemmaContext(
            user_prompt="Create one short visual scene.",
            source="none",
            media_metadata={"source": "none", "duration_seconds": 8.0},
        )
        target = self.nodes._target_profile_config_to_dict(
            self.nodes.TargetProfileConfig(
                target_profile="minimax_h3",
                minimax_h3_mode="t2va",
                target_duration_seconds=8.0,
                audio_mode="visual_only",
            )
        )
        prompt = (
            "integrated_multimodal_description: [Shot 1] A person crosses a quiet room in a wide view.\n\n"
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        )
        packet = {
            "minimax_h3_prompt": prompt,
            "metadata": {"minimax_h3_authoring_path": "native_bounded", "json_parse_valid": True},
        }
        ready, reasons = self.nodes._packet_generation_readiness(
            packet, context, target, prompt, context.media_metadata
        )
        self.assertTrue(ready, reasons)

    def test_short_but_complete_ref2va_prompt_keeps_editorial_findings_advisory(self):
        manifest = "<Picture 1>: actor identity and appearance reference."
        context = self.nodes.GemmaContext(
            user_prompt="A person walks through a doorway.",
            source="none",
            media_metadata={"source": "none", "duration_seconds": 8.0},
        )
        target = self.nodes._target_profile_config_to_dict(
            self.nodes.TargetProfileConfig(
                target_profile="minimax_h3",
                minimax_h3_mode="ref2va",
                target_duration_seconds=8.0,
                minimax_h3_shot_count="1",
                audio_mode="visual_only",
                minimax_h3_dialogue_mode="off",
            )
        )
        media = {**context.media_metadata, "minimax_h3_reference_manifest": manifest}
        prompt = (
            "subject_definitions:\n"
            "<Subject 1>: <Picture 1> A woman in a red coat with short dark hair and green eyes.\n"
            "<Picture 1>: Sole actor identity and appearance reference.\n\n"
            "summary:\n[reference generation] <Subject 1> walks through a doorway.\n\n"
            "retention_analysis:\n"
            "<Subject 1>: fully_preserved - The person maintains identity throughout.\n"
            "<Picture 1>: fully_preserved - The picture supplies the person's identity.\n\n"
            "detailed_description:\n[Shot 1] <Subject 1> walks through the doorway.\n\n"
            "overall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"
        )
        hard, advisory = self.nodes._minimax_h3_bounded_qa_reasons(prompt, context, target, media)
        self.assertEqual(hard, [])
        self.assertTrue(
            any(reason in advisory for reason in ("minimax_h3_ref_style_opening_missing", "minimax_h3_ref_detailed_description_short")),
            advisory,
        )
        packet = {"minimax_h3_prompt": prompt,
                  "metadata": {"minimax_h3_authoring_path": "native_bounded", "json_parse_valid": True}}
        ready, reasons = self.nodes._packet_generation_readiness(packet, context, target, prompt, media)
        self.assertTrue(ready, reasons)

    def test_retention_rows_are_not_misread_as_top_level_fields(self):
        manifest = "<Picture 1>: actor identity reference.\n<Audio 1>: approved soundtrack timing reference."
        prompt = (
            "subject_definitions:\n"
            "<Subject 1>: <Picture 1> A woman in a red coat.\n"
            "<Picture 1>: actor identity reference.\n"
            "<Audio 1>: approved soundtrack timing reference.\n\n"
            "summary:\n[reference generation + audio reference] The woman crosses a doorway with soundtrack timing.\n\n"
            "retention_analysis:\n"
            "<Subject 1>: fully_preserved - Keep the woman's identity.\n"
            "<Picture 1>: fully_preserved - Keep the actor's visible design.\n"
            "the soundtrack: reference - Follow its pulse without copying speech.\n"
            "<Audio 1>: reference - Follow its approved timing.\n\n"
            "detailed_description:\nA cinematic style. [Shot 1] <Subject 1> walks through a doorway.\n\n"
            "overall_soundscape:\nUse the soundtrack as a timing guide.\n\n"
            "non_diegetic_music:\nN/A"
        )
        reasons = self.nodes._minimax_h3_ref2va_validation_reasons(
            prompt,
            8,
            "Create one eight-second shot of a woman walking through a doorway.",
            "explicit_sound_design",
            reference_manifest=manifest,
            minimax_h3_shot_count="1",
            minimax_h3_dialogue_mode="off",
        )
        self.assertNotIn("minimax_h3_extra_top_level_field", reasons)
        injected_field = prompt.replace(
            "\n\nnon_diegetic_music:",
            "\n\nreview_notes: this is outside the six-field H3 contract.\n\nnon_diegetic_music:",
        )
        injected_reasons = self.nodes._minimax_h3_ref2va_validation_reasons(
            injected_field,
            8,
            "Create one eight-second shot of a woman walking through a doorway.",
            "explicit_sound_design",
            reference_manifest=manifest,
            minimax_h3_shot_count="1",
            minimax_h3_dialogue_mode="off",
        )
        self.assertIn("minimax_h3_extra_top_level_field", injected_reasons)

    def test_native_h3_authoring_makes_at_most_one_focused_repair(self):
        prompt = (
            "integrated_multimodal_description: [Shot 1] A medium shot follows one person crossing a quiet room.\n\n"
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        )
        context = self.nodes.GemmaContext(
            user_prompt="Create one short visual scene.",
            source="none",
            media_metadata={"source": "none", "duration_seconds": 8.0},
        )
        target = self.nodes._target_profile_config_to_dict(
            self.nodes.TargetProfileConfig(
                target_profile="minimax_h3",
                minimax_h3_mode="t2va",
                target_duration_seconds=8.0,
                audio_mode="visual_only",
                minimax_h3_dialogue_mode="off",
            )
        )
        model = self.nodes.RuntimeConfig(
            model_path="unused-model-path",
            backend="transformers_inprocess",
            dtype="auto",
            quantization="none",
            local_files_only=True,
            unload_policy="keep_loaded",
            max_memory_gb=20.0,
        )
        outputs = iter(("malformed first response", prompt))

        def fake_backend(_model, _model_prompt, _media, _tokens, _node_id, options, _results):
            self.assertEqual(options.stage, "h3_authoring")
            options.call_budget.claim()
            return next(outputs)

        with patch.object(self.nodes, "_run_backend_for_packet", side_effect=fake_backend):
            packet, _raw, _reasoning, _fallback, parse_valid, _warning, metadata = self.nodes._run_generation_packet(
                model,
                context,
                target,
                runtime_required=True,
                max_new_tokens=512,
                max_output_chars=8000,
            )

        self.assertTrue(parse_valid)
        self.assertEqual(metadata["model_call_count"], 2)
        self.assertEqual(metadata["max_authoring_calls"], 2)
        self.assertEqual(metadata["minimax_h3_authoring_path"], "native_bounded")
        self.assertTrue(metadata["ready_for_generation"])
        self.assertEqual(packet["minimax_h3_prompt"], prompt)

    def test_film_director_builds_three_reviewable_native_shot_slots(self):
        self.assertIn("VideoStudioFilmDirector", self.video_director.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            self.video_director.NODE_DISPLAY_NAME_MAPPINGS["VideoStudioFilmDirector"],
            "Video Studio — Direct H3 Film (3 Shot Pilot)",
        )
        self.assertEqual(self.video_director.VideoStudioFilmDirector.RETURN_TYPES[-1], "FLOAT")
        slots = self.video_director._film_director_slots(24 * 24)
        self.assertEqual(len(slots), 3)
        self.assertEqual([item["duration_seconds"] for item in slots], [8.0, 8.0, 8.0])
        direction = "A person walks through a sunlit doorway, pauses at the threshold, and turns toward the camera as warm light falls across their clothing."
        result = self.video_director._film_director_plan(
            {
                "concept": "A person finds a way forward.",
                "visual_motifs": "Warm doorways repeat across the story.",
                "shots": [
                    {"slot_id": slot["id"], "boundary": "cut" if index == 0 else "continue",
                     "brief": "The character advances the story.", "direction": direction}
                    for index, slot in enumerate(slots)
                ],
            },
            slots,
            [{"picture": 1, "role": "actor identity"}],
        )
        self.assertEqual(len(result["shots"]), 3)
        self.assertEqual(result["shots"][1]["boundary"], "continue")
        self.assertEqual(result["shots"][0]["prompt_format"], "minimax_h3_ref2va")
        sections = self.nodes._minimax_h3_ref_sections(result["shots"][0]["prompt"])
        self.assertIsNotNone(sections)
        self.assertEqual(re.findall(r"\[Shot (\d+)\]", sections["detailed_description"]), ["1"])
        self.assertIn("<Picture 1>", sections["subject_definitions"])
        self.assertIn("fully_copy", sections["retention_analysis"])
        rendered_instruction = self.video_director.sequence._director_prompt(
            result["shots"][0],
            8.0,
            {"performance_mode": "Natural"},
            [{"sha256": "reference-hash", "role": "actor identity", "picture": 1}],
            "cut",
        )
        self.assertIn("This generation covers 8.000000 seconds at 24 fps", rendered_instruction)
        self.assertIn("<Picture 1>", rendered_instruction)

    def test_h3_image_profile_exposes_named_edit_tasks_and_custom(self):
        choices = self.nodes.DiffusionGemmaMiniMaxH3ImageTargetProfile.INPUT_TYPES()["required"]["edit_type"][0]
        self.assertIn("character_swap", choices)
        self.assertIn("face_swap", choices)
        self.assertIn("local_edit", choices)
        self.assertIn("custom", choices)


if __name__ == "__main__":
    unittest.main()
