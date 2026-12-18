from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import unittest
import uuid
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "benchmarks" / "minimax_h3_film_director_v1"


def _read_fixture(name: str) -> dict:
    return json.loads((CORPUS / "fixtures" / name).read_text(encoding="utf-8"))


def _load_package():
    comfy_root = ROOT.parents[1]
    if str(comfy_root) not in sys.path:
        sys.path.append(str(comfy_root))
    package_name = f"diffusiongemma_h3_film_corpus_{uuid.uuid4().hex}"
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
    return package_name


class MiniMaxH3FilmDirectorCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        package_name = _load_package()
        cls.nodes = importlib.import_module(f"{package_name}.nodes")
        cls.studio = importlib.import_module(f"{package_name}.video_studio_director")

    def test_golden_pilot_contains_three_compiled_native_h3_prompts(self) -> None:
        golden = _read_fixture("pilot_lantern_golden.json")
        self.assertEqual(golden["case_id"], "pilot_lantern_three_shot")
        self.assertEqual(golden["shot_count"], 3)
        self.assertEqual(golden["runtime"]["result"], "completed")
        self.assertEqual(golden["runtime"]["director_model_calls"], 1)
        self.assertTrue(golden["runtime"]["sequence_compile_passed"])
        self.assertFalse(golden["source"]["approved"])
        self.assertFalse(golden["source"]["video_rendered"])
        for shot in golden["shots"]:
            with self.subTest(shot=shot["id"]):
                sections = self.nodes._minimax_h3_ref_sections(shot["prompt"])
                self.assertIsNotNone(sections)
                self.assertEqual(
                    list(sections),
                    [
                        "subject_definitions",
                        "summary",
                        "retention_analysis",
                        "detailed_description",
                        "overall_soundscape",
                        "non_diegetic_music",
                    ],
                )
                self.assertEqual(
                    re.findall(r"\[Shot\s+(\d+)\]", sections["detailed_description"]),
                    ["1"],
                )

    def test_model_authored_six_section_response_is_rejected(self) -> None:
        fixture = _read_fixture("model_authored_h3_sections.json")
        with self.assertRaisesRegex(ValueError, fixture["expected"]["error_fragment"]):
            self.studio._film_native_ref2va_prompt(
                fixture["direction"],
                [{"picture": 1, "role": "the adult woman identity reference"}],
                "A woman finds a lantern.",
                "A warm amber lantern glows in the dark.",
            )

    def test_shot_count_mismatch_is_rejected_before_compilation(self) -> None:
        fixture = _read_fixture("shot_count_mismatch.json")
        with self.assertRaisesRegex(ValueError, fixture["expected"]["error_fragment"]):
            self.studio._film_director_plan(
                fixture["plan"],
                fixture["slots"],
                fixture["references"],
            )

    def test_subject_overrun_and_unused_definition_are_blocked(self) -> None:
        fixture = _read_fixture("subject_usage_overrun.json")
        reasons = self.nodes._minimax_h3_prompt_validation_reasons(
            fixture["prompt"],
            fixture["duration_seconds"],
            fixture["brief"],
            minimax_h3_mode="ref2va",
            reference_manifest=fixture["reference_manifest"],
            minimax_h3_expected_subject_count=fixture["expected_subject_count"],
        )
        for reason in fixture["expected"]["reasons"]:
            self.assertIn(reason, reasons)
        gaps = self.nodes._minimax_h3_ref_subject_usage_gaps(fixture["prompt"])
        self.assertEqual([item["subject"] for item in gaps], [fixture["expected"]["unused_subject"]])

    def test_guard_off_legacy_dispatch_omits_backend_option_kwargs(self) -> None:
        fixture = _read_fixture("backend_options_leak.json")
        nodes = self.nodes
        runtime = nodes.RuntimeConfig(
            model_path="fixture-model",
            backend="transformers_inprocess",
            dtype="auto",
            quantization="none",
            local_files_only=True,
            unload_policy="unload_after_run",
            max_memory_gb=20.0,
            status={"ready": True, "supports_pixels": True},
        )
        context = nodes.GemmaContext(
            user_prompt="Describe the reference faithfully.",
            images=torch.zeros((1, 8, 8, 3)),
            source="image",
            media_metadata={"source": "image", "reference_image_count": 1, "image_role": "primary_image_source"},
        )
        packet = {
            "ltx_prompt": "A verified prompt.",
            "ideogram_prompt": "",
            "minimax_h3_prompt": "",
            "negative_prompt": "",
            "scene_segments": [],
            "metadata": {"target_profile": fixture["target_profile"], "ready_for_generation": True, "blocked_reasons": []},
        }
        legacy_result = (packet, "raw", "", "", True, "", packet["metadata"])
        with patch.object(nodes, "_run_generation_packet_legacy", return_value=legacy_result) as legacy:
            nodes._run_generation_packet(
                runtime,
                context,
                nodes.TargetProfileConfig(target_profile=fixture["target_profile"]),
                grounding_guard_config={"mode": fixture["guard_mode"]},
            )
        legacy.assert_called_once()
        for key in fixture["expected"]["legacy_kwargs_must_omit"]:
            self.assertNotIn(key, legacy.call_args.kwargs)

    def test_h3_guard_off_uses_bounded_native_dispatch(self) -> None:
        nodes = self.nodes
        runtime = nodes.RuntimeConfig(
            model_path="fixture-model",
            backend="transformers_inprocess",
            dtype="auto",
            quantization="none",
            local_files_only=True,
            unload_policy="unload_after_run",
            max_memory_gb=20.0,
            status={"ready": True, "supports_pixels": True},
        )
        context = nodes.GemmaContext(
            user_prompt="Create a short H3 video from the supplied image.",
            images=torch.zeros((1, 8, 8, 3)),
            source="image",
            media_metadata={"source": "image", "reference_image_count": 1, "image_role": "primary_image_source"},
        )
        target = nodes.TargetProfileConfig(
            target_profile="minimax_h3",
            minimax_h3_mode="ref2va",
        )
        packet = {
            "ltx_prompt": "",
            "ideogram_prompt": "",
            "minimax_h3_prompt": "native H3 packet",
            "negative_prompt": "",
            "scene_segments": [],
            "metadata": {"target_profile": "minimax_h3", "ready_for_generation": True, "blocked_reasons": []},
        }
        bounded_result = (packet, "raw", "", "", True, "", packet["metadata"])
        with patch.object(nodes, "_run_minimax_h3_bounded_packet", return_value=bounded_result) as bounded, \
             patch.object(nodes, "_run_generation_packet_legacy") as legacy:
            result = nodes._run_generation_packet(
                runtime,
                context,
                target,
                grounding_guard_config={"mode": "off"},
            )
        bounded.assert_called_once()
        legacy.assert_not_called()
        self.assertEqual(result[0]["minimax_h3_prompt"], "native H3 packet")
        self.assertEqual(result[0]["metadata"]["target_profile"], "minimax_h3")


if __name__ == "__main__":
    unittest.main()
