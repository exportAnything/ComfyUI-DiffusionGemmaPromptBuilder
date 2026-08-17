from __future__ import annotations

import importlib.util
import json
import sys
import unittest
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
SCHEMA = ROOT / "schemas" / "splatstage_show_blueprint.schema.json"

DIRECTOR_NODE_IDS = {
    "DiffusionGemmaModelLoader",
    "DiffusionGemmaContextHub",
    "DiffusionGemmaH3ReferenceContext",
    "DiffusionGemmaTargetProfile",
    "DiffusionGemmaLTX25TargetProfile",
    "DiffusionGemmaMiniMaxH3TargetProfile",
    "DiffusionGemmaIdeogram4TargetProfile",
    "DiffusionGemmaGroundingGuardSettings",
    "DiffusionGemmaCoTGenerator",
    "DiffusionGemmaJSONSplitter",
    "DiffusionGemmaGenerationGate",
    "DiffusionGemmaBranchGenerationGate",
}
EXPERIMENTAL_NODE_IDS = {
    "DiffusionGemmaSplatStagePlanner",
    "DiffusionGemmaSplatStageEfficientPlanner",
}
OPTIONAL_NODE_IDS = {
    "DiffusionGemmaReferencePrep",
    "DiffusionGemmaH3ReferencePairPrep",
}


def load_nodes_module():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    package_name = f"diffusiongemma_splatstage_fixture_{uuid.uuid4().hex}"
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


class SplatStagePlannerMusicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()
        cls.schema = json.loads(SCHEMA.read_text(encoding="utf-8"))

    def test_strict_schema_is_bundled_with_the_package(self) -> None:
        self.assertEqual(self.nodes._splatstage_blueprint_schema_path(), SCHEMA)

    def test_prompt_requests_a_full_song_before_the_video_excerpt(self) -> None:
        prompt = self.nodes._splatstage_blueprint_prompt(
            "make a pop-music video",
            42,
            self.schema,
            duration_seconds=20.0,
            aspect_ratio="16:9",
        )
        self.assertIn("complete 90-second source song", prompt)
        self.assertIn("final video uses a 20-second excerpt", prompt)
        self.assertIn("two separately generated performer clips", prompt)
        self.assertIn("one performer object, one background object, and one FX object", prompt)
        self.assertIn("never arrays or clip-specific lists", prompt)
        self.assertIn("16 to 36 non-empty lines", prompt)
        self.assertIn("SAM3 object-category bundle", prompt)
        self.assertIn("wide-brimmed mariachi hat", prompt)
        self.assertIn("electric guitar", prompt)
        self.assertIn("positive_prompt must use affirmative visual language only", prompt)
        self.assertIn('"schema":"splatstage.show_blueprint"', prompt)
        self.assertIn('"version":1', prompt)
        self.assertIn(
            'Never put the schema document identifier "splatstage.show_blueprint@1"',
            prompt,
        )

    def test_planner_contract_supports_ten_or_twenty_seconds(self) -> None:
        spec = self.nodes.DiffusionGemmaSplatStagePlanner.INPUT_TYPES()["required"][
            "duration_seconds"
        ][1]
        self.assertEqual(spec["min"], 10.0)
        self.assertEqual(spec["max"], 20.0)
        self.assertEqual(spec["default"], 20.0)

    def test_full_song_lyric_budget_accepts_48_lines_but_not_49(self) -> None:
        def blueprint(line_count: int) -> dict:
            return {
                "schema": "splatstage.show_blueprint",
                "version": 1,
                "project_title": "Song",
                "creative_summary": "A compact performance video.",
                "music": {
                    "ace_tags": "bright pop",
                    "vocal_mode": "vocal_hook",
                    "lyrics": "\n".join(
                        f"Original lyric line {index}" for index in range(line_count)
                    ),
                    "bpm": 120,
                    "key": "C major",
                    "time_signature": "4",
                    "language": "en",
                },
                "performer": {
                    "label": "Singer",
                    "positive_prompt": "One singer performing",
                    "negative_prompt": "crowd",
                    "segmentation_prompt": "the singer",
                },
                "background": {
                    "positive_prompt": "Abstract lights",
                    "negative_prompt": "people",
                },
                "fx": {
                    "positive_prompt": "Prism sparks",
                    "negative_prompt": "people, text",
                    "blend_mode": "screen",
                    "key_mode": "luminance",
                    "opacity": 0.5,
                },
                "editing": {
                    "background_density": "musical",
                    "fx_density": "musical",
                    "music_reactivity": 0.5,
                },
                "finish": {"style_preset": "broadcast_clean"},
            }

        self.assertEqual(
            self.nodes._splatstage_blueprint_errors(
                blueprint(48), self.schema
            ),
            [],
        )
        self.assertTrue(
            any(
                "at most 48" in error
                for error in self.nodes._splatstage_blueprint_errors(
                    blueprint(49), self.schema
                )
            )
        )

    def test_segmentation_prompt_uses_separate_sam3_object_categories(self) -> None:
        valid = {
            "schema": "splatstage.show_blueprint",
            "version": 1,
            "project_title": "Mariachi",
            "creative_summary": "A cyberpunk mariachi performance.",
            "music": {
                "ace_tags": "cyberpunk mariachi",
                "vocal_mode": "instrumental",
                "lyrics": "[Instrumental]",
                "bpm": 128,
                "key": "G minor",
                "time_signature": "4",
                "language": "en",
            },
            "performer": {
                "label": "Lead mariachi",
                "positive_prompt": "One cyberpunk mariachi playing a glowing guitar",
                "negative_prompt": "crowd",
                "segmentation_prompt": (
                    "cyberpunk mariachi musician, black charro suit, "
                    "wide-brimmed mariachi hat, glowing electric guitar"
                ),
            },
            "background": {
                "positive_prompt": "Martian landscape",
                "negative_prompt": "people",
            },
            "fx": {
                "positive_prompt": "isolated sparks",
                "negative_prompt": "people, text",
                "blend_mode": "screen",
                "key_mode": "luminance",
                "opacity": 0.5,
            },
            "editing": {
                "background_density": "musical",
                "fx_density": "musical",
                "music_reactivity": 0.5,
            },
            "finish": {"style_preset": "broadcast_clean"},
        }
        self.assertEqual(
            self.nodes._splatstage_blueprint_errors(valid, self.schema),
            [],
        )
        leaked = json.loads(json.dumps(valid))
        leaked["fx"]["positive_prompt"] = "Neon sparks, no words, text-free overlay"
        polarity_errors = self.nodes._splatstage_blueprint_errors(leaked, self.schema)
        self.assertTrue(any("affirmative visual language" in error for error in polarity_errors))
        invalid = json.loads(json.dumps(valid))
        invalid["performer"]["segmentation_prompt"] = (
            "the musician in the charro suit and guitar"
        )
        self.assertTrue(
            any(
                "separate the performer" in error
                for error in self.nodes._splatstage_blueprint_errors(
                    invalid, self.schema
                )
            )
        )

    def test_two_option_lane_lists_are_seed_addressed_to_one_coherent_contract(self) -> None:
        candidate = {
            "performer": [{"label": "firefighter"}, {"label": "country singer"}],
            "background": [{"name": "fire station"}, {"name": "burning skyline"}],
            "fx": [{"name": "embers"}, {"name": "smoke"}],
        }
        normalized, report = self.nodes._normalize_splatstage_lane_cardinality(
            candidate,
            selection_index=5,
        )
        self.assertEqual(normalized["performer"]["label"], "country singer")
        self.assertEqual(normalized["background"]["name"], "burning skyline")
        self.assertEqual(normalized["fx"]["name"], "smoke")
        self.assertEqual(report["performer"]["selected_index"], 1)
        self.assertIsInstance(candidate["performer"], list)

    def test_malformed_or_oversized_lane_lists_remain_invalid(self) -> None:
        candidate = {
            "performer": [{"label": "a"}, {"label": "b"}, {"label": "c"}],
            "background": [],
            "fx": ["not an object"],
        }
        normalized, report = self.nodes._normalize_splatstage_lane_cardinality(
            candidate,
            selection_index=0,
        )
        self.assertEqual(normalized, candidate)
        self.assertEqual(report, {})

    def test_schema_document_id_alias_is_canonicalized_only_for_matching_version(self) -> None:
        candidate = {
            "schema": "splatstage.show_blueprint@1",
            "version": 1,
            "project_title": "Alias candidate",
        }
        normalized, report = self.nodes._normalize_splatstage_blueprint_identity(
            candidate,
            self.schema,
        )
        self.assertEqual(normalized["schema"], "splatstage.show_blueprint")
        self.assertEqual(report["input_schema"], "splatstage.show_blueprint@1")
        self.assertEqual(candidate["schema"], "splatstage.show_blueprint@1")

        wrong_version = dict(candidate, version=2)
        unchanged, report = self.nodes._normalize_splatstage_blueprint_identity(
            wrong_version,
            self.schema,
        )
        self.assertEqual(unchanged, wrong_version)
        self.assertEqual(report, {})

        unknown_alias = dict(candidate, schema="splatstage.show_blueprint@999")
        unchanged, report = self.nodes._normalize_splatstage_blueprint_identity(
            unknown_alias,
            self.schema,
        )
        self.assertEqual(unchanged, unknown_alias)
        self.assertEqual(report, {})


class EfficientSplatStagePlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()
        cls.schema = json.loads(
            (ROOT / "schemas" / "splatstage_efficient_show_blueprint.schema.json").read_text(
                encoding="utf-8"
            )
        )

    @staticmethod
    def valid_blueprint() -> dict:
        return {
            "schema": "splatstage.efficient_show_blueprint",
            "version": 1,
            "project_title": "Cyber Mariachi",
            "creative_summary": "A cyberpunk mariachi performance on Mars.",
            "music": {
                "ace_tags": "cyber mariachi pop, vocal hook",
                "vocal_mode": "vocal_hook",
                "lyrics": "[Verse]\nRed dust in the light\n[Chorus]\nPlay it to the stars",
                "bpm": 124,
                "key": "C major",
                "time_signature": "4",
                "language": "en",
            },
            "performer": {
                "identity_description": "One cyberpunk mariachi guitarist in a black charro suit",
                "positive_prompt": "Full-body performance beneath magenta concert light",
                "negative_prompt": "crowd, duplicate person, text, logos",
                "segmentation_prompt": "mariachi guitarist, mariachi hat, charro suit, electric guitar",
                "variations": [
                    "Low-angle strumming with a slow dolly",
                    "Energetic side view with rhythmic footwork",
                    "Centered hero framing with sweeping arm motion",
                ],
            },
            "background": {
                "positive_prompt": "Martian neon concert architecture and red dust",
                "negative_prompt": "people, performers, crowd, text, logos",
                "variations": [
                    "Wide canyon stage with drifting haze",
                    "Graphic orbital city vista with slow parallax",
                ],
            },
            "fx": {
                "positive_prompt": "Isolated luminous prismatic guitar-wave geometry on a pure black background",
                "negative_prompt": "people, faces, text, words, letters, logos, symbols",
                "blend_mode": "screen",
                "key_mode": "luminance",
                "opacity": 0.55,
            },
            "editing": {"density": "musical", "music_reactivity": "medium"},
            "finish": {"style_preset": "broadcast_clean"},
        }

    def test_schema_requires_exact_candidate_counts_and_affirmative_prompts(self) -> None:
        value = self.valid_blueprint()
        self.assertEqual(
            self.nodes._splatstage_efficient_blueprint_errors(value, self.schema), []
        )
        value["performer"]["variations"] = value["performer"]["variations"][:2]
        value["fx"]["positive_prompt"] = "Glowing particles, no words, text-free"
        errors = self.nodes._splatstage_efficient_blueprint_errors(value, self.schema)
        self.assertTrue(any("variations" in error for error in errors))
        self.assertTrue(any("affirmative" in error for error in errors))

    def test_prompt_locks_full_song_short_assets_and_semantic_union(self) -> None:
        prompt = self.nodes._splatstage_efficient_blueprint_prompt(
            "make a pop-music video", 42, self.schema
        )
        self.assertIn("complete 90-second song", prompt)
        self.assertIn("three separate five-second performer videos", prompt)
        self.assertIn("canonical performer identity first", prompt)
        self.assertIn("only concrete silhouette-extending items actually present", prompt)
        self.assertIn("richly art-directed luminous motif", prompt)
        self.assertIn("limited color palette", prompt)
        self.assertIn("rhythmic energy or", prompt)
        self.assertIn("clear spatial composition", prompt)
        self.assertIn("Do not name TouchDesigner", prompt)
        self.assertIn("locked TouchDesigner-inspired", prompt)
        self.assertIn("affirmative visual language", prompt)

    def test_fx_creative_slot_rejects_software_or_interface_language(self) -> None:
        value = self.valid_blueprint()
        value["fx"]["positive_prompt"] = (
            "TouchDesigner application screenshot with a cyan particle vortex"
        )
        errors = self.nodes._splatstage_efficient_blueprint_errors(value, self.schema)
        self.assertTrue(
            any("locked TouchDesigner-inspired" in error for error in errors)
        )

    def test_efficient_segmentation_rejects_free_standing_generic_categories(self) -> None:
        value = self.valid_blueprint()
        value["performer"]["segmentation_prompt"] = (
            "mariachi guitarist, face and head, hair and worn headwear, "
            "costume and worn accessories, held instrument and attached props"
        )
        errors = self.nodes._splatstage_efficient_blueprint_errors(value, self.schema)
        self.assertTrue(any("identity-specific items" in error for error in errors))

    def test_efficient_segmentation_uses_identity_and_specific_items_only(self) -> None:
        value = self.valid_blueprint()
        value["performer"]["segmentation_prompt"] = (
            "cyberpunk mariachi guitarist, face and head, hair and worn headwear, "
            "black charro suit, electric guitar"
        )
        normalized = self.nodes._normalize_splatstage_efficient_segmentation(value)
        segmentation = normalized["performer"]["segmentation_prompt"]
        self.assertTrue(
            segmentation.startswith("One cyberpunk mariachi guitarist in a black charro suit")
        )
        self.assertNotIn("face and head", segmentation)
        self.assertNotIn("hair and worn headwear", segmentation)
        self.assertIn("black charro suit", segmentation)
        self.assertIn("electric guitar", segmentation)
        self.assertLessEqual(len(segmentation.split(",")), 6)
        self.assertEqual(
            self.nodes._splatstage_efficient_blueprint_errors(normalized, self.schema),
            [],
        )
        self.assertEqual(
            normalized["performer"]["positive_prompt"],
            value["performer"]["positive_prompt"],
        )

    def test_efficient_planner_is_registered_with_safe_widget_contract(self) -> None:
        self.assertIs(
            self.nodes.NODE_CLASS_MAPPINGS["DiffusionGemmaSplatStageEfficientPlanner"],
            self.nodes.DiffusionGemmaSplatStageEfficientPlanner,
        )
        required = self.nodes.DiffusionGemmaSplatStageEfficientPlanner.INPUT_TYPES()[
            "required"
        ]
        self.assertEqual(required["max_new_tokens"][1]["default"], 3072)
        self.assertGreaterEqual(required["max_new_tokens"][1]["min"], 1024)
        self.assertNotIn("duration_seconds", required)


class ExportedNodeSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()

    def test_export_map_has_model_specific_targets_plus_optional_and_experimental_nodes(self) -> None:
        expected = DIRECTOR_NODE_IDS | OPTIONAL_NODE_IDS | EXPERIMENTAL_NODE_IDS
        self.assertEqual(set(self.nodes.NODE_CLASS_MAPPINGS), expected)
        self.assertEqual(set(self.nodes.NODE_DISPLAY_NAME_MAPPINGS), expected)

    def test_experimental_planners_are_visibly_separate(self) -> None:
        for node_id in DIRECTOR_NODE_IDS:
            self.assertEqual(
                self.nodes.NODE_CLASS_MAPPINGS[node_id].CATEGORY,
                self.nodes.CATEGORY,
            )
        for node_id in EXPERIMENTAL_NODE_IDS:
            self.assertEqual(
                self.nodes.NODE_CLASS_MAPPINGS[node_id].CATEGORY,
                self.nodes.EXPERIMENTAL_MOTION_CATEGORY,
            )
            self.assertTrue(
                self.nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id].endswith("(Experimental)")
            )
        for node_id in OPTIONAL_NODE_IDS:
            self.assertEqual(
                self.nodes.NODE_CLASS_MAPPINGS[node_id].CATEGORY,
                self.nodes.OPTIONAL_CATEGORY,
            )


if __name__ == "__main__":
    unittest.main()
