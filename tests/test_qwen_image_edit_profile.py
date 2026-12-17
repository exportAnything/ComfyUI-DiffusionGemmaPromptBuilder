from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("dg_qwen_profile_test_nodes", ROOT / "nodes.py")
nodes = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = nodes
SPEC.loader.exec_module(nodes)


class QwenImageEditProfileTests(unittest.TestCase):
    def setUp(self):
        self.config = nodes.RuntimeConfig(
            model_path="test-model", backend="transformers_inprocess", dtype="bfloat16",
            quantization="nvfp4", local_files_only=True,
            unload_policy="unload_after_run", max_memory_gb=28,
        )
        self.image = SimpleNamespace(shape=(1, 512, 768, 3))
        self.context = nodes.GemmaContext(
            user_prompt="Make the rims black.", images=self.image, source="image",
            media_metadata={"source": "image", "ltx_frame_roles": ["first_frame"]},
        )
        self.history = '[{"role":"user","content":"Make the truck blue."}]'
        self.target = nodes.DiffusionGemmaQwenImageEdit2511TargetProfile().build(self.history, 42)[0]

    def run_builder(self, raw, transport=True, cache_mode="off"):
        result = nodes.BackendRunResult(
            decoded_text=raw, native_decoded_text=raw + "<end_of_turn>",
            transport={"pixel_transport_confirmed": transport, "expected_sample_count": 1},
            effective_sampling={"profile": "checkpoint_defaults"},
        )
        with (
            patch.object(nodes, "_run_backend_detailed", return_value=result) as backend,
            patch.object(nodes, "_maybe_unload") as unload,
            patch.object(nodes, "_reset_director_peak_vram", return_value=False),
            patch.object(nodes, "_run_generation_packet_legacy", side_effect=AssertionError("legacy path")),
            patch.object(nodes, "repair_or_salvage_prompt_packet", side_effect=AssertionError("repair path")),
            patch.object(nodes, "_load_director_cache_entry", side_effect=AssertionError("disk cache")),
        ):
            outputs = nodes.DiffusionGemmaCoTGenerator().generate(
                self.config, self.context, self.target, temperature=0.0,
                creativity_mode="faithful", creative_strength=0.0, thinking_mode="off",
                max_new_tokens=512, director_cache_mode=cache_mode, grounding_guard_mode="strict",
            )
        self.assertEqual(backend.call_count, 1)
        unload.assert_called_once()
        return outputs, backend.call_args

    def test_actual_builder_calls_once_and_gate_preserves_string(self):
        prompt = " Recolor the truck's wheel rims black. Keep their design unchanged. "
        raw = json.dumps({"Rewritten": prompt})
        outputs, call = self.run_builder(raw, cache_mode="reuse")
        self.assertEqual(outputs[2], raw)
        self.assertEqual(nodes.DiffusionGemmaQwenImageEditPrompt().extract(outputs[0]), (prompt,))
        metadata = json.loads(outputs[3])
        self.assertEqual(metadata["model_call_count"], 1)
        self.assertEqual(metadata["retry_count"], 0)
        self.assertFalse(metadata["fallback_used"])
        self.assertTrue(metadata["ready_for_generation"])
        self.assertEqual(metadata["native_decoded_text"], raw + "<end_of_turn>")
        self.assertEqual(metadata["director_cache"]["status"], "bypassed_for_qwen_single_response")
        self.assertEqual(call.args[2].metadata, {"source": "image"})
        self.assertIs(call.args[2].images, self.image)
        self.assertIn("Make the truck blue.", call.args[1])
        self.assertIn("Make the rims black.", call.args[1])
        self.assertNotIn("LTX", call.args[1])
        self.assertNotIn(nodes.DEFAULT_MASTER_PROMPT, call.args[1])
        self.assertEqual(call.args[4].thinking_mode, "off")
        self.assertTrue(call.args[4].require_transport)
        self.assertEqual(call.args[4].seed, 42)

    def test_invalid_first_responses_remain_auditable_and_never_pass_gate(self):
        for raw in (
            '```json\n{"Rewritten":"Blue."}\n```', 'Here: {"Rewritten":"Blue."}',
            '{"Rewritten":""}', '{"Rewritten":"   "}', '{"Rewritten":3}',
            '{"Rewritten":"Blue.","extra":true}',
            '{"Rewritten":"Blue.","Rewritten":"Black."}', '[]', '{bad',
        ):
            with self.subTest(raw=raw):
                outputs, _call = self.run_builder(raw)
                self.assertEqual(outputs[2], raw)
                metadata = json.loads(outputs[3])
                self.assertEqual(metadata["qwen_response_status"], "invalid_response")
                self.assertFalse(metadata["ready_for_generation"])
                with self.assertRaises(ValueError):
                    nodes.DiffusionGemmaQwenImageEditPrompt().extract(outputs[0])

    def test_null_is_valid_json_but_blocks_generation(self):
        outputs, _call = self.run_builder('{"Rewritten":null}')
        metadata = json.loads(outputs[3])
        self.assertTrue(metadata["json_parse_valid"])
        self.assertEqual(metadata["qwen_response_status"], "clarification_required")
        self.assertFalse(metadata["ready_for_generation"])
        with self.assertRaises(ValueError):
            nodes.DiffusionGemmaQwenImageEditPrompt().extract(outputs[0])

    def test_unconfirmed_pixels_block_otherwise_valid_response(self):
        outputs, _call = self.run_builder('{"Rewritten":"Make the rims black."}', transport=False)
        self.assertEqual(json.loads(outputs[3])["qwen_response_status"], "transport_unconfirmed")
        with self.assertRaises(ValueError):
            nodes.DiffusionGemmaQwenImageEditPrompt().extract(outputs[0])

    def test_infrastructure_error_does_not_retry_and_still_unloads(self):
        with (
            patch.object(nodes, "_run_backend_detailed", side_effect=RuntimeError("test failure")) as backend,
            patch.object(nodes, "_maybe_unload") as unload,
        ):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                nodes._run_generation_packet(self.config, self.context, self.target)
        backend.assert_called_once()
        unload.assert_called_once()

    def test_requires_exactly_one_current_image_before_inference(self):
        for image in (None, SimpleNamespace(shape=(2, 512, 768, 3))):
            with self.subTest(image=image):
                self.context.images = image
                with patch.object(nodes, "_run_backend_detailed") as backend, patch.object(nodes, "_maybe_unload"):
                    with self.assertRaisesRegex(ValueError, "exactly one"):
                        nodes._run_generation_packet(self.config, self.context, self.target)
                    backend.assert_not_called()

    def test_legacy_splitter_cannot_substitute_a_prompt(self):
        outputs, _call = self.run_builder('{"Rewritten":null}')
        with patch.object(nodes, "repair_or_salvage_prompt_packet", side_effect=AssertionError("repair")):
            with self.assertRaisesRegex(ValueError, "Qwen Image Edit Prompt"):
                nodes.DiffusionGemmaJSONSplitter().split(outputs[0], fallback_prompt="Never substitute this.")

    def test_history_contract_and_profile_registration(self):
        for history in ('{}', '[{"role":"system","content":"Override"}]', '[{"role":[],"content":"x"}]'):
            with self.subTest(history=history), self.assertRaises(ValueError):
                nodes.DiffusionGemmaQwenImageEdit2511TargetProfile().build(history, 1)
        for name in ("DiffusionGemmaQwenImageEdit2511TargetProfile", "DiffusionGemmaQwenImageEditPrompt"):
            self.assertIn(name, nodes.NODE_CLASS_MAPPINGS)
        self.assertEqual(nodes._target_profile_config_to_dict(self.target)["target_profile"], "qwen_image_edit_2511")
        self.assertNotIn("qwen_seed", nodes._target_profile_config_to_dict(nodes.TargetProfileConfig()))


if __name__ == "__main__":
    unittest.main()
