from __future__ import annotations

import importlib.util
import json
import sys
import unittest
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_nodes_module():
    comfy_root = ROOT.parents[1]
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    package_name = f"diffusiongemma_escaped_field_transport_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        package_name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    return sys.modules[f"{package_name}.nodes"]


class MiniMaxH3EscapedFieldTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = load_nodes_module()

    @staticmethod
    def captured_candidate():
        return (
            "integrated_multimodal_description: [Shot 1] A medium shot captures a slender, green grey alien with "
            "large black eyes standing in front of a red Ford pickup truck in a desert landscape at sunset. The "
            "sky is a gradient of purple, orange, and yellow. The alien remains stationary, facing the camera. "
            "At 00:01.000, a small, sharp explosion erupts in the distant background behind the truck, sending a "
            "brief flash of orange light and a small cloud of dust and smoke into the air. The camera remains "
            "completely locked-off in a stable view, maintaining the composition as the explosion occurs. The "
            "final frame holds on the alien standing still in front of the red truck under the fading light of "
            "the desert sky.\n" + r"\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        )

    def reasons(self, prompt):
        return self.nodes._minimax_h3_prompt_validation_reasons(
            prompt, 2.0, audio_mode="visual_only", minimax_h3_shot_count="1",
            minimax_h3_dialogue_mode="off",
        )

    def test_captured_gate_candidate_repairs_only_two_field_separators(self):
        candidate = self.captured_candidate()
        self.assertEqual(len(candidate), 757)
        self.assertIn("minimax_h3_field_spacing_invalid", self.reasons(candidate))
        repaired, repairs = self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va")
        expected = candidate.replace("\n" + r"\noverall_soundscape:", "\n\noverall_soundscape:").replace(
            r"\n\nnon_diegetic_music:", "\n\nnon_diegetic_music:"
        )
        self.assertEqual(repaired, expected)
        self.assertEqual(repairs, ["canonicalized_escaped_field_newlines"])
        self.assertEqual(self.reasons(repaired), [])

    def test_already_canonical_is_idempotent(self):
        repaired, _ = self.nodes._repair_minimax_h3_t2va_contract_transport(self.captured_candidate(), "t2va")
        self.assertEqual(self.nodes._repair_minimax_h3_t2va_contract_transport(repaired, "t2va"), (repaired, []))

    def test_literal_visible_text_and_other_escapes_are_not_decoded(self):
        candidate = self.captured_candidate().replace(
            "The sky is a gradient", r'The sign displays "A\nB" and the literal path C:\new. The sky is a gradient'
        )
        repaired, repairs = self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va")
        self.assertEqual(repairs, ["canonicalized_escaped_field_newlines"])
        self.assertIn(r'"A\nB"', repaired)
        self.assertIn(r"C:\new", repaired)

    def test_footer_like_quoted_creative_text_is_untouched(self):
        for quote in ('"', "'", "`"):
            with self.subTest(quote=quote):
                candidate = 'integrated_multimodal_description: [Shot 1] A sign displays ' + quote + self.captured_candidate().split("the desert sky.", 1)[1] + quote + '.'
                self.assertEqual(self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va"), (candidate, []))
                self.assertTrue(self.reasons(candidate))

    def test_ordinary_apostrophes_do_not_prevent_field_repair(self):
        candidate = self.captured_candidate().replace("The alien remains", "The truck's body doesn't move. The alien remains")
        repaired, repairs = self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va")
        self.assertEqual(repairs, ["canonicalized_escaped_field_newlines"])
        self.assertIn("The truck's body doesn't move.", repaired)
        self.assertEqual(self.reasons(repaired), [])

    def test_doubled_literal_backslashes_are_not_decoded(self):
        candidate = self.captured_candidate().replace("\\n", "\\\\n")
        self.assertEqual(self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va"), (candidate, []))
        self.assertTrue(self.reasons(candidate))

    def test_real_audio_and_empty_audio_remain_blocked(self):
        for value, reason in (("Wind and explosion sounds.", "minimax_h3_visual_only_audio_fields_invalid"), ("", "minimax_h3_empty_overall_soundscape")):
            with self.subTest(value=value):
                candidate = self.captured_candidate().replace("overall_soundscape: N/A", "overall_soundscape: " + value)
                repaired, repairs = self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va")
                self.assertEqual(repairs, ["canonicalized_escaped_field_newlines"])
                self.assertIn(reason, self.reasons(repaired))
                self.assertIn("overall_soundscape: " + value, repaired)

    def test_missing_duplicate_and_out_of_order_fields_remain_blocked(self):
        base = self.captured_candidate()
        candidates = (
            base.replace("overall_soundscape:", "wrong_field:"),
            base + "\n\noverall_soundscape: N/A",
            base.replace("overall_soundscape:", "TEMP:").replace("non_diegetic_music:", "overall_soundscape:").replace("TEMP:", "non_diegetic_music:"),
            base.replace(r"\n\nnon_diegetic_music:", r"\nnon_diegetic_music:"),
        )
        for candidate in candidates:
            with self.subTest(candidate=candidate[-100:]):
                repaired, _ = self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "t2va")
                self.assertTrue(self.reasons(repaired))

    def test_ref2va_is_unchanged(self):
        candidate = self.captured_candidate()
        self.assertEqual(self.nodes._repair_minimax_h3_t2va_contract_transport(candidate, "ref2va"), (candidate, []))

    def test_packet_preserves_original_candidate_and_repair_marker(self):
        candidate = self.captured_candidate()
        raw = json.dumps({"minimax_h3_prompt": candidate})
        context = self.nodes.GemmaContext(user_prompt="Add a small distant explosion at one second.", source="none", media_metadata={"source": "none"})
        target = self.nodes.TargetProfileConfig(target_profile="minimax_h3", minimax_h3_mode="t2va", audio_mode="visual_only", target_duration_seconds=2.0, minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off")
        packet, parse_valid, warning = self.nodes.repair_or_salvage_prompt_packet(raw, context, target)
        self.assertTrue(parse_valid)
        self.assertEqual(warning, "")
        self.assertEqual(json.loads(raw)["minimax_h3_prompt"], candidate)
        self.assertEqual(packet["metadata"]["minimax_h3_t2va_field_transport_original_prompt"], candidate)
        self.assertIn("canonicalized_escaped_field_newlines", packet["metadata"]["minimax_h3_t2va_contract_transport_repairs"])
        self.assertEqual(self.reasons(packet["minimax_h3_prompt"]), [])
