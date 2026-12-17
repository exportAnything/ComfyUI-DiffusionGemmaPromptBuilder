from __future__ import annotations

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
    package_name = f"diffusiongemma_h3_image_prompt_{uuid.uuid4().hex}"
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


class MiniMaxH3ImagePromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()

    def image_prompt(self) -> str:
        return (
            "Edit <Picture 1>. Move only the rose tattoo from <Picture 2> onto the person's outer forearm. "
            "Match its scale, angle, skin contour, and lighting. Preserve the person's identity and all other details."
        )

    def image_context(self, image_count: int = 2):
        return self.nodes.GemmaContext(
            user_prompt="Move the rose tattoo from one person to the other.",
            images=torch.zeros((image_count, 32, 32, 3)),
            source="image",
            media_metadata={"source": "image"},
        )

    def image_target(self):
        return self.nodes.DiffusionGemmaMiniMaxH3ImageTargetProfile().build()[0]

    def test_image_mode_canonicalizes_picture_tags_without_video_fields(self) -> None:
        prompt = self.nodes._normalize_minimax_h3_prompt(
            "Edit <picture 1>. Transfer the feature shown in <image 2>.",
            "ref2img",
        )
        self.assertEqual(
            prompt,
            "Edit <Picture 1>. Transfer the feature shown in <Picture 2>.",
        )
        self.assertEqual(
            self.nodes._minimax_h3_prompt_validation_reasons(
                self.image_prompt(),
                0.0,
                "Move the tattoo.",
                "visual_only",
                8000,
                "ref2img",
                minimax_h3_image_reference_count=2,
            ),
            [],
        )

    def test_image_prompt_validation_requires_ordered_references_and_plain_paragraph(self) -> None:
        missing = "Edit <Picture 1>. Preserve the person's identity and apply the requested local change."
        self.assertIn(
            "minimax_h3_image_picture_reference_missing",
            self.nodes._minimax_h3_image_prompt_validation_reasons(missing, 2),
        )
        out_of_range = self.image_prompt() + " Use <Picture 3> only as a reference."
        self.assertIn(
            "minimax_h3_image_undeclared_picture_reference",
            self.nodes._minimax_h3_image_prompt_validation_reasons(out_of_range, 2),
        )
        self.assertIn(
            "minimax_h3_image_video_structure",
            self.nodes._minimax_h3_image_prompt_validation_reasons(
                self.image_prompt() + "\n\noverall_soundscape: N/A", 2
            ),
        )
        self.assertIn(
            "minimax_h3_image_not_single_paragraph",
            self.nodes._minimax_h3_image_prompt_validation_reasons(
                self.image_prompt() + "\nPreserve the base image.", 2
            ),
        )
        self.assertIn(
            "minimax_h3_image_not_single_paragraph",
            self.nodes._minimax_h3_image_prompt_validation_reasons(
                self.image_prompt() + r"\nPreserve the base image.", 2
            ),
        )
        self.assertIn(
            "minimax_h3_image_reference_limit_exceeded",
            self.nodes._minimax_h3_image_prompt_validation_reasons(self.image_prompt(), 17),
        )

    def test_context_assigns_base_and_ordered_donor_roles_and_fails_closed(self) -> None:
        context = self.nodes._context_with_minimax_h3_image_context(
            self.image_context(), self.image_target()
        )
        self.assertEqual(context.media_metadata["minimax_h3_mode"], "ref2img")
        self.assertEqual(context.media_metadata["minimax_h3_image_reference_count"], 2)
        self.assertIn("edit base", context.media_metadata["image_roles"][0])
        self.assertIn("reference 2", context.media_metadata["image_roles"][1])
        with self.assertRaisesRegex(ValueError, "requires at least one still image"):
            self.nodes._context_with_minimax_h3_image_context(
                self.nodes.GemmaContext(source="none", media_metadata={"source": "none"}),
                self.image_target(),
            )
        with self.assertRaisesRegex(ValueError, "at most 16"):
            self.nodes._context_with_minimax_h3_image_context(
                self.image_context(17), self.image_target()
            )

    def test_transformer_transport_labels_images_in_native_picture_order(self) -> None:
        metadata = {
            "source": "image",
            "minimax_h3_mode": "ref2img",
            "minimax_h3_image_reference_count": 2,
        }
        media_context = self.nodes.MediaContext(
            images=torch.zeros((2, 4, 4, 3)),
            source="image",
            metadata=metadata,
        )
        with patch.object(self.nodes, "_image_batch_to_pil", return_value=["base", "donor"]):
            messages, processor_kwargs = self.nodes._transformers_messages_and_processor_kwargs(
                "Edit <Picture 1> using <Picture 2>.", media_context
            )
        content = messages[0]["content"]
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(content[0]["text"], "<Picture 1> pixel evidence.")
        self.assertEqual(content[1], {"type": "image", "image": "base"})
        self.assertEqual(content[2]["text"], "<Picture 2> pixel evidence.")
        self.assertEqual(content[3], {"type": "image", "image": "donor"})
        self.assertIn("<Picture 1> is the image being edited", content[4]["text"])
        self.assertEqual(content[5]["text"], "Edit <Picture 1> using <Picture 2>.")
        self.assertEqual(processor_kwargs, {})

    def test_model_prompt_uses_image_contract_without_t2va_sections(self) -> None:
        prompt = self.nodes._build_model_prompt(
            "Move only the rose tattoo from the donor onto the person in the base image.",
            self.nodes.DEFAULT_MASTER_PROMPT,
            "minimax_h3",
            {
                "source": "image",
                "minimax_h3_mode": "ref2img",
                "minimax_h3_image_reference_count": 2,
                "reference_image_count": 2,
                "image_roles": ["edit base", "tattoo donor"],
            },
            audio_mode="visual_only",
            negative_prompt_mode="empty",
            minimax_h3_mode="ref2img",
        )
        self.assertIn("MiniMax H3 Image editing prompt only", prompt)
        self.assertIn("<Picture 1> is always the base image", prompt)
        self.assertIn("minimax_h3_image_reference_count", prompt)
        self.assertNotIn("integrated_multimodal_description", prompt)
        self.assertNotIn("overall_soundscape", prompt)
        self.assertNotIn("[Shot 1]", prompt)

    def test_native_and_plain_text_parsers_accept_one_image_paragraph(self) -> None:
        prompt = self.image_prompt()
        self.assertEqual(
            self.nodes._extract_complete_minimax_h3_plain_prompt(prompt, "ref2img"),
            prompt,
        )
        native, report_id, fact_ids, _repairs = self.nodes._strict_native_minimax_h3_prompt(
            f"{prompt}\n\nGROUNDING_EVIDENCE_REPORT_ID: dggr-test\nUSED_GROUNDING_FACT_IDS: fact-1",
            "ref2img",
        )
        self.assertEqual(native, prompt)
        self.assertEqual(report_id, "dggr-test")
        self.assertEqual(fact_ids, ["fact-1"])
        self.assertEqual(
            self.nodes._extract_complete_minimax_h3_plain_prompt(
                "integrated_multimodal_description: [Shot 1] wrong format", "ref2img"
            ),
            "",
        )

    def test_splitter_keeps_image_metadata_and_drops_video_only_controls(self) -> None:
        packet = {
            "minimax_h3_prompt": self.image_prompt(),
            "scene_segments": [],
            "metadata": {},
        }
        outputs = self.nodes._packet_to_prompt_outputs(
            packet,
            self.image_context(),
            self.image_target(),
            8000,
        )
        metadata = json.loads(outputs[7])
        self.assertEqual(outputs[8], self.image_prompt())
        self.assertEqual(metadata["minimax_h3_image_reference_count"], 2)
        self.assertTrue(metadata["minimax_h3_image_prompt_contract_satisfied"])
        self.assertNotIn("minimax_h3_planning_duration_seconds", metadata)
        self.assertNotIn("minimax_h3_dialogue_diagnostics", metadata)

    def test_refinement_uses_image_edit_repair_contract(self) -> None:
        prompt = self.nodes._build_minimax_h3_refinement_prompt(
            "Move the tattoo from the donor image to the base person's forearm.",
            self.image_prompt(),
            0.0,
            "visual_only",
            ["minimax_h3_image_picture_reference_missing"],
            "ref2img",
            native_prompt_only=False,
            minimax_h3_image_reference_count=2,
        )
        self.assertIn("MiniMax H3 Image editing prompt", prompt)
        self.assertIn("source definitions", prompt)
        self.assertIn("Picture 1 is the edit base", prompt)
        self.assertNotIn("non_diegetic_music", prompt)
        self.assertIn('"minimax_h3_prompt"', prompt)


if __name__ == "__main__":
    unittest.main()
