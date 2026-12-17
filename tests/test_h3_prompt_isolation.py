from __future__ import annotations

import copy
import importlib.util
import json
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
    package_name = f"diffusiongemma_h3_prompt_isolation_{uuid.uuid4().hex}"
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
    return sys.modules[f"{package_name}.nodes"]


class H3PromptIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()

    def context(self):
        return self.nodes.GemmaContext(
            user_prompt="Create a concise ten-second scene.",
            source="none",
            media_metadata={"source": "none", "duration_seconds": 10.0},
        )

    def h3_target(self):
        return self.nodes.TargetProfileConfig(
            target_profile="minimax_h3",
            minimax_h3_mode="t2va",
        )

    def test_bare_thought_only_output_is_reasoning_not_candidate_answer(self) -> None:
        raw = (
            "thought\n"
            "The user wants a MiniMax H3 video prompt from an image.\n"
            "- `ltx_prompt`: Empty.\n"
            "- `ideogram_prompt`: An alternate still-image prompt.\n"
            "- `minimax_h3_prompt`: Draft the requested timeline.\n"
            "*Refining&#x20;**`minimax_h3_prompt`**&#x20;content:*\n"
            "[Shot 1] A close-up holds on the subject.\n"
            "`non_diegetic_music`: Somber strings transition to fast-"
        )

        reasoning, answer = self.nodes._split_reasoning_and_answer(raw)

        self.assertEqual(answer, "")
        self.assertIn("The user wants a MiniMax H3 video prompt", reasoning)
        self.assertIn("minimax_h3_prompt", reasoning)
        self.assertIn("Somber strings transition to fast-", reasoning)

    def test_minimal_h3_json_is_expanded_to_the_host_packet(self) -> None:
        h3_prompt = (
            "integrated_multimodal_description: [Shot 1] A locked medium shot "
            "holds on a performer beneath a single spotlight. The final frame "
            "holds on the performer centered beneath the unchanged light.\n\n"
            "overall_soundscape: Quiet room tone and soft fabric movement.\n\n"
            "non_diegetic_music: N/A"
        )
        packet, parse_valid, warning = self.nodes.repair_or_salvage_prompt_packet(
            json.dumps({"minimax_h3_prompt": h3_prompt}),
            self.context(),
            self.h3_target(),
            deterministic_transport_repair=True,
        )

        self.assertTrue(parse_valid)
        self.assertEqual(warning, "")
        self.assertEqual(packet["minimax_h3_prompt"], h3_prompt)
        self.assertEqual(packet["ltx_prompt"], "")
        self.assertEqual(packet["ideogram_prompt"], "")
        self.assertEqual(packet["negative_prompt"], "")
        self.assertEqual(packet["scene_segments"], [])
        self.assertEqual(
            packet["metadata"]["host_structural_repairs"],
            [
                "completed_inactive_packet_field:ltx_prompt",
                "completed_inactive_packet_field:ideogram_prompt",
                "completed_inactive_packet_field:negative_prompt",
                "completed_inactive_packet_field:scene_segments",
            ],
        )
        self.assertTrue(packet["metadata"]["model_output_json_parse_valid"])

    def test_unambiguous_three_digit_cut_timestamp_is_canonicalized(self) -> None:
        prompt = (
            "integrated_multimodal_description: [Shot 1] A locked wide shot "
            "establishes the subject. [Shot 2] At 04:500, the camera cuts to "
            "a close-up and remains locked-off in a stable view. The final frame "
            "holds on the centered subject.\n\n"
            "overall_soundscape: Quiet room tone.\n\n"
            "non_diegetic_music: N/A"
        )

        repaired, repairs = self.nodes._repair_minimax_h3_t2va_contract_transport(
            prompt,
            "t2va",
        )

        self.assertIn("[Shot 2] At 00:04.500, the camera cuts to", repaired)
        self.assertNotIn("At 04:500", repaired)
        self.assertIn("canonicalized_timed_cut_timestamps", repairs)

    def test_h3_model_prompt_excludes_inactive_target_contracts_and_controls(self) -> None:
        sentinel_values = (
            "DO_NOT_LEAK_LTX_CONTROL",
            "DO_NOT_LEAK_IDEOGRAM_CONTROL",
            "DO_NOT_LEAK_LTX_METADATA",
            "DO_NOT_LEAK_IDEOGRAM_METADATA",
        )
        model_prompt = self.nodes._build_model_prompt(
            "A performer turns toward a spotlight.",
            self.nodes.DEFAULT_MASTER_PROMPT,
            "minimax_h3",
            {
                "source": "none",
                "duration_seconds": 10.0,
                "minimax_h3_mode": "t2va",
                "ltx_generation_mode": sentinel_values[2],
                "ideogram_render_style": sentinel_values[3],
            },
            ltx_style=sentinel_values[0],
            ideogram_render_style=sentinel_values[1],
            ideogram_exact_text="DO_NOT_LEAK_IDEOGRAM_EXACT_TEXT",
            thinking_mode="off",
            minimax_h3_mode="t2va",
        )

        self.assertIn('"minimax_h3_prompt":', model_prompt)
        self.assertIn(
            "The JSON object must contain minimax_h3_prompt, and no other top-level keys.",
            model_prompt,
        )
        for forbidden in (
            "ltx_prompt",
            "ideogram_prompt",
            "scene_segments",
            '"ltx_',
            '"ltx25_',
            '"ideogram_',
            *sentinel_values,
            "DO_NOT_LEAK_IDEOGRAM_EXACT_TEXT",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, model_prompt)

    def test_h3_refinement_prompt_excludes_inactive_target_contracts(self) -> None:
        refinement_prompt = self.nodes._build_minimax_h3_refinement_prompt(
            "A silent two-shot orbital rescue scene.",
            "candidate",
            10.0,
            "auto_scene_audio",
            ["minimax_h3_ref_sections_invalid"],
            "ref2va",
            "<Picture 1>: sole visual reference",
        )

        self.assertIn('"minimax_h3_prompt"', refinement_prompt)
        for inactive_field in (
            '"ltx_prompt"',
            '"ideogram_prompt"',
            '"negative_prompt"',
            '"scene_segments"',
            '"metadata"',
        ):
            with self.subTest(inactive_field=inactive_field):
                self.assertNotIn(inactive_field, refinement_prompt)

    def runtime(self):
        return self.nodes.RuntimeConfig(
            model_path="unused-local-checkpoint",
            backend="transformers_inprocess",
            dtype="auto",
            quantization="none",
            local_files_only=True,
            unload_policy="unload_after_run",
            max_memory_gb=20.0,
            status={"ready": True, "supports_pixels": True},
        )

    def test_visual_only_model_and_repair_instructions_do_not_request_event_sounds(self) -> None:
        for mode in ("t2va", "ref2va"):
            with self.subTest(mode=mode):
                prompt = self.nodes._build_minimax_h3_refinement_prompt(
                    "A window breaks and flames remain inside it.", "malformed scene JSON", 5.0,
                    "visual_only", ["json_parse_invalid"], mode,
                    minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off",
                )
                self.assertIn("Set overall_soundscape and non_diegetic_music to N/A", prompt)
                self.assertNotIn("Put event sounds beside their visible causes", prompt)
                self.assertNotIn("synchronized sound, and a resolved final state", prompt)
        for audio_mode in ("visual_only", "auto_scene_audio"):
            prompt = self.nodes._build_model_prompt(
                "A window breaks and flames remain inside it.", self.nodes.DEFAULT_MASTER_PROMPT,
                "minimax_h3", {"source": "none"}, audio_mode=audio_mode, minimax_h3_mode="t2va",
            )
            self.assertEqual("- Place each event-specific sound beside" in prompt, audio_mode != "visual_only")
            self.assertEqual("Write 1-4 sentences of ambience" in prompt, audio_mode != "visual_only")
            self.assertNotIn("...; overall_soundscape: ...;", prompt)
        with_sound = self.nodes._build_minimax_h3_refinement_prompt(
            "A window breaks.", "candidate", 5.0, "auto_scene_audio", ["json_parse_invalid"], "t2va",
        )
        self.assertIn("Put event sounds beside their visible causes", with_sound)

    def test_malformed_visual_only_output_retries_with_audio_policy_and_keeps_strict_gate(self) -> None:
        context = self.nodes.GemmaContext(
            user_prompt="The camera zooms toward the right window as it breaks outward. Flames and black smoke remain inside that window.",
            source="none", media_metadata={"source": "none", "duration_seconds": 5.0},
        )
        target = self.nodes.TargetProfileConfig(
            target_profile="minimax_h3", minimax_h3_mode="t2va", target_duration_seconds=5.0,
            minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off", audio_mode="visual_only",
        )
        picture = (
            "integrated_multimodal_description: [Shot 1] A high-angle wide view shows a red brick facade. "
            "The camera slowly zooms toward the rightmost window as its glass breaks outward. "
            "Orange flames expand inside that window and black smoke rises along its frame. "
            "The final frame holds on the right window filled with flames and smoke, with the other windows intact.\n\n"
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        )
        malformed = '{"minimax_h3_prompt": "' + picture + '"}'
        calls = []
        def backend(_config, prompt, *_args, **_kwargs):
            calls.append(prompt)
            if len(calls) == 1:
                return malformed
            self.assertIn("json_parse_invalid", prompt)
            self.assertIn("Set overall_soundscape and non_diegetic_music to N/A", prompt)
            self.assertNotIn("Put event sounds beside their visible causes", prompt)
            return json.dumps({"minimax_h3_prompt": picture})
        with patch.object(self.nodes, "_run_backend_for_packet", side_effect=backend):
            result = self.nodes._run_generation_packet_legacy(
                self.runtime(), context, target, runtime_required=True, manage_unload=False,
            )
        self.assertEqual(len(calls), 2)
        self.assertTrue(result[6]["ready_for_generation"])
        self.assertTrue(result[6]["json_parse_valid"])
        self.assertFalse(result[6]["used_template_fallback"])
        self.assertEqual(result[0]["minimax_h3_prompt"], picture)
        passed = self.nodes.DiffusionGemmaGenerationGate().gate(
            picture, True, json.dumps(result[6]), validation_policy="strict",
        )
        self.assertEqual(passed[0], picture)
        noisy = picture.replace("overall_soundscape: N/A", "overall_soundscape: Glass shatters and fire crackles.")
        with patch.object(self.nodes, "_run_backend_for_packet", return_value=json.dumps({"minimax_h3_prompt": noisy})):
            blocked = self.nodes._run_generation_packet_legacy(
                self.runtime(), context, target, runtime_required=True, manage_unload=False,
            )
        self.assertFalse(blocked[6]["ready_for_generation"])
        with self.assertRaisesRegex(ValueError, "blocked generation"):
            self.nodes.DiffusionGemmaGenerationGate().gate(
                blocked[0]["minimax_h3_prompt"], False, json.dumps(blocked[6]), validation_policy="strict",
            )

    def test_recorded_visual_only_retry_normalizes_only_absence_punctuation(self) -> None:
        raw = (ROOT / "tests/fixtures/t2va_visual_only_absence_punctuation_response.txt").read_text(encoding="utf-8")
        authored = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["minimax_h3_prompt"].replace("\\n", "\n")
        self.assertIn("overall_soundscape: N/A;", authored)
        context = self.nodes.GemmaContext(
            user_prompt="As the camera zooms into the building facade an explosion blows out only the window on the right, and a fireball follows closely after, the flames linger as the room is now engulfed in flames and black smoke.",
            source="none", media_metadata={"source": "none", "duration_seconds": 5.0},
        )
        target = self.nodes.TargetProfileConfig(
            target_profile="minimax_h3", minimax_h3_mode="t2va", target_duration_seconds=5.0,
            minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off", audio_mode="visual_only",
        )
        malformed = '{"minimax_h3_prompt": "' + authored + '"}'
        with patch.object(self.nodes, "_run_backend_for_packet", side_effect=[malformed, raw]) as backend:
            result = self.nodes._run_generation_packet_legacy(
                self.runtime(), context, target, runtime_required=True, manage_unload=False,
            )
        self.assertEqual(backend.call_count, 2)
        self.assertTrue(result[6]["ready_for_generation"])
        self.assertTrue(result[6]["json_parse_valid"])
        self.assertFalse(result[6]["used_template_fallback"])
        self.assertEqual(result[0]["minimax_h3_prompt"].split("\n\noverall_soundscape:")[0], authored.split("\noverall_soundscape:")[0])
        self.assertTrue(result[0]["minimax_h3_prompt"].endswith("overall_soundscape: N/A\n\nnon_diegetic_music: N/A"))
        self.assertEqual(self.nodes.DiffusionGemmaGenerationGate().gate(
            result[0]["minimax_h3_prompt"], True, json.dumps(result[6]), validation_policy="strict",
        )[0], result[0]["minimax_h3_prompt"])
        for body in ("Glass shatters; fire crackles.", "N/A; except glass shattering", "N/A with distant fire", ";"):
            noisy = authored.replace("overall_soundscape: N/A;", "overall_soundscape: " + body)
            normalized = self.nodes._normalize_minimax_h3_prompt(noisy)
            self.assertIn("overall_soundscape: " + body, normalized)
            reasons = self.nodes._minimax_h3_prompt_validation_reasons(
                normalized, 5.0, context.user_prompt, "visual_only", 8000, "t2va", "", "1", "off",
            )
            self.assertIn("minimax_h3_visual_only_audio_fields_invalid", reasons)

    def image_context(self):
        return self.nodes.GemmaContext(
            user_prompt="Describe the reference faithfully.",
            images=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
            source="image",
            media_metadata={
                "source": "image",
                "reference_image_count": 1,
                "image_role": "primary_image_source",
            },
        )

    def grounded_ledger(self, registry: dict) -> dict:
        asset = registry["assets"][0]
        sample = asset["samples"][0]
        return {
            "schema": "dg-grounding-ledger/1",
            "analysis_status": "grounded",
            "observed_facts": [
                {
                    "fact_id": "fact-1",
                    "claim": "A directly visible subject is present.",
                    "confidence": "high",
                    "categories": ["object"],
                    "evidence": [
                        {
                            "asset_id": asset["asset_id"],
                            "sample_ordinal": sample["sample_ordinal"],
                            "source_frame_index": sample["source_frame_index"],
                            "timecode_seconds": sample["timecode_seconds"],
                        }
                    ],
                    "typed_claims": [],
                }
            ],
            "inferred_facts": [],
            "creative_additions": [],
            "uncertainties": [],
            "grounding_failure_reasons": [],
        }

    def backend_result(self, ledger: dict, stage: str):
        return self.nodes.BackendRunResult(
            decoded_text=json.dumps(ledger),
            transport={
                "pixel_transport_confirmed": True,
                "not_applicable": False,
                "mismatch_reasons": [],
            },
            telemetry={
                "schema_version": "dg-denoising-telemetry/1",
                "forward_count": 2,
                "snapshots": [{"canvas": 1, "step": 1}],
                "stream_ended": True,
                "final_output": {"text": [], "token_count": [1]},
                "errors": [],
                "refusal": {"detected": False},
            },
            effective_sampling={"profile": "checkpoint_defaults"},
            timing={"total_seconds": 0.01},
            stage=stage,
        )

    @staticmethod
    def packet(prompt: str, ready: bool) -> dict:
        return {
            "ltx_prompt": "",
            "ideogram_prompt": "",
            "minimax_h3_prompt": prompt,
            "negative_prompt": "",
            "scene_segments": [],
            "metadata": {
                "target_profile": "minimax_h3",
                "ready_for_generation": ready,
                "blocked_reasons": [] if ready else ["json_parse_invalid"],
            },
        }

    def test_audit_retry_forces_thinking_off_in_call_and_backend_options(self) -> None:
        context = self.image_context()
        registry = self.nodes._grounding_asset_registry(context)
        ledger = self.grounded_ledger(registry)
        invalid_packet = self.packet("salvaged invalid H3 output", False)
        valid_packet = self.packet("strict JSON retry result", True)
        observed_calls: list[tuple[str, str, str]] = []

        def audit_legacy(*args, **kwargs):
            options = kwargs["backend_options"]
            options.call_budget.claim()
            observed_calls.append((args[9], options.thinking_mode, options.stage))
            kwargs["backend_results"].append(
                self.backend_result(ledger, options.stage)
            )
            if options.stage == "audit_director":
                return (
                    copy.deepcopy(invalid_packet),
                    "thought\nunfinished planning",
                    "unfinished planning",
                    "",
                    False,
                    "salvaged malformed output",
                    copy.deepcopy(invalid_packet["metadata"]),
                )
            packet = copy.deepcopy(valid_packet)
            return packet, "compiler raw", "", "", True, "", packet["metadata"]

        with patch.object(
            self.nodes,
            "_run_generation_packet_legacy",
            side_effect=audit_legacy,
        ) as legacy, patch.object(self.nodes, "_maybe_unload"):
            result = self.nodes._run_generation_packet(
                self.runtime(),
                context,
                self.h3_target(),
                thinking_mode="on",
                grounding_guard_config={
                    "mode": "audit",
                    "retry_on_uncertain": True,
                },
            )

        self.assertEqual(legacy.call_count, 2)
        self.assertEqual(
            observed_calls,
            [
                ("on", "on", "audit_director"),
                ("off", "off", "audit_director_retry"),
            ],
        )
        self.assertEqual(result[0]["minimax_h3_prompt"], "strict JSON retry result")


if __name__ == "__main__":
    unittest.main()
