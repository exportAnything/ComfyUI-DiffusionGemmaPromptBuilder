from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_model_target_profile_nodes import load_nodes_module


class IdeogramCaptionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()

    def caption(self, blocks):
        return {
            "high_level_description": "Flat typographic artwork.",
            "style_description": {
                "aesthetics": "minimal",
                "lighting": "uniform",
                "medium": "graphic_design",
                "art_style": "flat typography",
            },
            "compositional_deconstruction": {
                "background": "Solid white.",
                "elements": [
                    {"type": "text", "bbox": [100 + index * 150, 200, 200 + index * 150, 800],
                     "text": text, "desc": f"Typography group {index + 1}."}
                    for index, text in enumerate(blocks)
                ],
            },
        }

    def repair(self, caption, approved):
        return self.nodes._repair_ideogram_caption_object(
            caption, "Flat typographic artwork.", "3:4", "flat typography", approved,
        )

    def model_prompt(self, target):
        return self.nodes._build_model_prompt(
            "A clear typographic layout.", self.nodes.DEFAULT_MASTER_PROMPT, target,
            {"source": "none"}, ideogram_exact_text="ALBA BOTANICAL HAND WASH 300 mL",
            thinking_mode="off",
        )

    def test_exact_single_quote_and_label_partitions_are_preserved_and_idempotent(self):
        for blocks in (
            ["CLOSED"],
            ["This editing app makes gen AI easier than ever", "- News Man"],
            ["ALBA", "BOTANICAL", "HAND WASH", "300 mL"],
        ):
            with self.subTest(blocks=blocks):
                caption = self.caption(blocks)
                original = copy.deepcopy(caption)
                approved = " ".join(blocks)
                first = self.repair(caption, approved)
                self.assertEqual(first, original)
                self.assertEqual(self.repair(first, approved), first)
                self.assertEqual(caption, original)

    def test_native_asymmetric_boxes_and_interleaved_objects_keep_order(self):
        caption = self.caption(["ALBA", "BOTANICAL"])
        elements = caption["compositional_deconstruction"]["elements"]
        elements.insert(1, {"type": "obj", "bbox": [350, 100, 550, 200], "desc": "Small leaf illustration."})
        repaired = self.repair(caption, "ALBA BOTANICAL")
        self.assertEqual(repaired["compositional_deconstruction"]["elements"], elements)
        self.assertEqual(elements[0]["bbox"], [100, 200, 200, 800])
        self.assertEqual(list(repaired["compositional_deconstruction"]["elements"][0]), ["type", "bbox", "text", "desc"])

    def test_inexact_partitions_keep_bad_copy_visible_and_do_not_suppress_existing_fallback(self):
        approved = "ALBA BOTANICAL HAND WASH 300 mL"
        for blocks in (
            ["ALBA", "HAND WASH", "300 mL"],
            ["ALBA", "BOTANICAL", "HAND WASH", "300 ml"],
            ["BOTANICAL", "ALBA", "HAND WASH", "300 mL"],
            ["ALBA", "ALBA", "BOTANICAL", "HAND WASH", "300 mL"],
            ["ALBA", "BOTANICAL", "HAND WASH", "300 mL!"],
        ):
            with self.subTest(blocks=blocks):
                caption = self.caption(blocks)
                first = self.repair(caption, approved)
                texts = [item["text"] for item in first["compositional_deconstruction"]["elements"]]
                self.assertEqual(texts, blocks + [approved])
                self.assertEqual(self.repair(first, approved), first)

    def test_existing_complete_block_does_not_gain_another_copy(self):
        caption = self.caption(["CLOSED", "EXTRA"])
        self.assertEqual(self.repair(caption, "CLOSED"), caption)

    def test_no_approved_text_does_not_invent_a_text_block(self):
        caption = self.caption([])
        caption["compositional_deconstruction"]["elements"] = [{"type": "obj", "desc": "A leaf illustration."}]
        self.assertEqual(self.repair(caption, ""), caption)

    def test_final_caption_serialization_keeps_four_native_text_blocks(self):
        blocks = ["ALBA", "BOTANICAL", "HAND WASH", "300 mL"]
        caption = self.caption(blocks)
        encoded = self.nodes._ideogram_prompt_value_to_text(
            caption, "Flat typographic artwork.", "3:4", "flat typography", " ".join(blocks), True, 8000,
        )
        self.assertEqual(json.loads(encoded), caption)

    def test_model_instructions_teach_native_axes_and_literal_typography(self):
        prompt = self.model_prompt("ideogram4")
        self.assertIn("[top, left, bottom, right]", prompt)
        self.assertIn("[y_min, x_min, y_max, x_max]", prompt)
        self.assertIn("first and third coordinates are vertical", prompt)
        self.assertIn("[100, 200, 300, 800]", prompt)
        self.assertIn("top 10%, left 20%, bottom 30%, right 80%", prompt)
        self.assertIn('type="text"', prompt)
        self.assertIn('textless type="obj"', prompt)
        self.assertIn("joined with one space", prompt)
        self.assertIn("without adding, repeating or reordering words", prompt)

    def test_other_target_prompts_do_not_receive_ideogram_layout_rules(self):
        for target in ("ltx", "minimax_h3"):
            with self.subTest(target=target):
                prompt = self.model_prompt(target)
                self.assertNotIn("[top, left, bottom, right]", prompt)
                self.assertNotIn('textless type="obj"', prompt)
                self.assertNotIn("[100, 200, 300, 800]", prompt)

    def test_instruction_file_change_invalidates_existing_director_cache_identity(self):
        self.assertIn("nodes.py", self.nodes._DIRECTOR_IMPLEMENTATION_FILES)
        runtime = self.nodes.RuntimeConfig(
            model_path="unused", backend="transformers_inprocess", dtype="auto", quantization="none",
            local_files_only=True, unload_policy="unload_after_run", max_memory_gb=20.0,
        )
        context = self.nodes.GemmaContext(user_prompt="A flat label.", source="none", media_metadata={"source": "none"})
        target = self.nodes.TargetProfileConfig(target_profile="ideogram4")
        common = dict(temperature=0.45, creativity_mode="faithful", creative_strength=0.35,
                      thinking_mode="off", max_new_tokens=1280)
        with tempfile.TemporaryDirectory() as temporary:
            instruction_file = Path(temporary) / "nodes.py"
            instruction_file.write_text("old instructions", encoding="utf-8")
            with patch.object(self.nodes, "__file__", str(instruction_file)):
                before = self.nodes._director_cache_key(runtime, context, target, {"mode": "strict", "seed": 726413}, **common)
                instruction_file.write_text("native y-first bbox and literal typography instructions", encoding="utf-8")
                after = self.nodes._director_cache_key(runtime, context, target, {"mode": "strict", "seed": 726413}, **common)
                repeated = self.nodes._director_cache_key(runtime, context, target, {"mode": "strict", "seed": 726413}, **common)
        self.assertNotEqual(before, after)
        self.assertEqual(after, repeated)


if __name__ == "__main__":
    unittest.main()
