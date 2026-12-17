from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "17_minimax_h3_ref2va_advertisement_music3_v2_organized.json"
ARTIFACT = ROOT / "examples" / "18_minimax_h3_ref2va_supplied_treatment_music3_v1_organized.json"
SOLVERA = ROOT / "examples" / "presets" / "solvera_cute_is_bold_15s.txt"
GLOWBLOOM = ROOT / "examples" / "presets" / "glowbloom_brighten_in_between_30s.txt"
GLOWBLOOM_API = ROOT / "examples" / "api" / "16_minimax_h3_ref2va_advertisement_glowbloom_v1_api.json"
V1 = ROOT / "examples" / "16_minimax_h3_ref2va_advertisement_music3_v1.json"
V6 = ROOT / "examples" / "15_minimax_h3_ref2va_music_video_v6.json"

SOURCE_SHA256 = "fbd6033d5d6887334e2389c1072d54eff51e988b49ef3452673bd2b00052b639"
ARTIFACT_SHA256 = "e30634e3ac64135755f25dea90bbb0475260a8214155268dd99c9032b06d2b28"
V1_SHA256 = "e0d13fb13159e2bcedf5472109731b596dda91ab82cf63fa808c65ef8c2a4a03"
V6_SHA256 = "594f6aef94531f87b74659e1e8004cccdff00716d0cfe263cee6bf2149545c83"
SOLVERA_RAW_PROMPT_SHA256 = "fdcd165e3af3f7d8d2c1782728dbb2fe10bf286a5e40d48ef493c19dd5d7362e"


SPEC = importlib.util.spec_from_file_location(
    "advertisement_treatment_v1_migration",
    ROOT / "tools" / "migrate_advertisement_treatment_v1.py",
)
if SPEC is None or SPEC.loader is None:  # pragma: no cover
    raise RuntimeError("Could not load Advertisement Treatment v1 migration module.")
migration = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = migration
SPEC.loader.exec_module(migration)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _node(workflow: dict[str, object], node_id: int) -> dict[str, object]:
    matches = [node for node in workflow["nodes"] if int(node["id"]) == node_id]
    if len(matches) != 1:
        raise AssertionError(f"Expected one node {node_id}; found {len(matches)}.")
    return matches[0]


def _origin(
    workflow: dict[str, object], target_id: int, input_name: str
) -> tuple[int, int]:
    target = _node(workflow, target_id)
    target_input = next(
        item for item in target["inputs"] if item.get("name") == input_name
    )
    link = next(
        item for item in workflow["links"] if int(item[0]) == int(target_input["link"])
    )
    return int(link[1]), int(link[2])


class AdvertisementTreatmentWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_bytes = SOURCE.read_bytes()
        cls.source = json.loads(cls.source_bytes.decode("utf-8"))
        cls.workflow = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        cls.solvera_prompt = SOLVERA.read_text(encoding="utf-8").rstrip("\r\n")

    def test_artifact_and_all_known_good_sources_have_locked_hashes(self):
        self.assertEqual(_sha(SOURCE), SOURCE_SHA256)
        self.assertEqual(_sha(ARTIFACT), ARTIFACT_SHA256)
        self.assertEqual(_sha(V1), V1_SHA256)
        self.assertEqual(_sha(V6), V6_SHA256)
        self.assertEqual(
            hashlib.sha256(self.solvera_prompt.encode("utf-8")).hexdigest(),
            SOLVERA_RAW_PROMPT_SHA256,
        )
        migration.validate(self.workflow, SOURCE_SHA256, self.solvera_prompt)

    def test_migration_is_deterministic_and_does_not_mutate_source(self):
        source_before = SOURCE.read_bytes()
        source_object = json.loads(source_before.decode("utf-8"))
        generated = migration.migrate(
            source_object,
            SOURCE_SHA256,
            self.solvera_prompt,
        )
        generated_bytes = migration._json_bytes(generated)
        self.assertEqual(generated_bytes, ARTIFACT.read_bytes())
        self.assertEqual(SOURCE.read_bytes(), source_before)
        self.assertEqual(source_object, self.source)

    def test_fresh_identity_and_prompt_authority_lineage(self):
        self.assertEqual(self.workflow["id"], migration.WORKFLOW_UUID)
        self.assertNotEqual(self.workflow["id"], self.source["id"])
        marker = self.workflow["extra"][migration.MARKER]
        self.assertTrue(marker["source_workflow_is_never_overwritten"])
        self.assertTrue(marker["supplied_treatment_is_creative_authority"])
        self.assertEqual(marker["source_workflow_file_sha256"], SOURCE_SHA256)
        self.assertEqual(marker["default_raw_prompt_sha256"], SOLVERA_RAW_PROMPT_SHA256)
        self.assertEqual(_node(self.workflow, 143)["widgets_values"], [self.solvera_prompt])

    def test_default_solvera_assets_are_real_repo_and_comfy_input_names(self):
        names = [
            "solvera_p1_primary_hero_v1.png",
            "solvera_p2_same_identity_looks_v1.png",
            "solvera_p3_fashion_campaign_assets_v1.png",
        ]
        expected_widgets = [f"diffusiongemma/solvera/{name}" for name in names]
        self.assertEqual(
            [_node(self.workflow, node_id)["widgets_values"][0] for node_id in (1, 79, 81)],
            expected_widgets,
        )
        for name in names:
            path = ROOT / "examples" / "assets" / "solvera" / name
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 10_000)

    def test_no_old_campaign_product_director_or_end_card_contract_survives(self):
        all_nodes = list(self.workflow["nodes"])
        for subgraph in self.workflow["definitions"]["subgraphs"]:
            all_nodes.extend(subgraph["nodes"])
        types = {str(node.get("type", "")) for node in all_nodes}
        self.assertFalse(types.intersection(migration.FORBIDDEN_NODE_TYPES))
        self.assertNotIn("DiffusionGemmaAdvertisementSoundtrackContract", types)
        self.assertNotIn("DiffusionGemmaAdvertisementMusic3PromptAdapter", types)
        rendered = json.dumps(self.workflow, ensure_ascii=False)
        self.assertNotIn("Deterministic 3s GLOWBLOOM end card", rendered)
        self.assertNotIn("FIND YOUR BRIGHT SIDE", rendered)
        self.assertNotIn("SIP THE SHIFT", rendered)

    def test_treatment_director_owns_h3_music_assets_and_timed_finishing(self):
        self.assertEqual(_origin(self.workflow, 144, "source_contract_json"), (143, 0))
        self.assertEqual(
            _origin(self.workflow, 144, "reference_asset_manifest_json"),
            (84, 7),
        )
        self.assertEqual(_origin(self.workflow, 145, "treatment_json"), (144, 0))
        self.assertEqual(_origin(self.workflow, 145, "base_h3_prompt"), (144, 1))
        self.assertEqual(_origin(self.workflow, 90, "caption"), (144, 7))
        self.assertEqual(_origin(self.workflow, 90, "lyrics"), (144, 10))
        self.assertEqual(_origin(self.workflow, 95, "music3_expected_bpm"), (144, 8))
        self.assertEqual(_origin(self.workflow, 147, "source_contract_json"), (143, 0))
        self.assertEqual(_origin(self.workflow, 147, "treatment_json"), (144, 0))
        self.assertEqual(_node(self.workflow, 144)["widgets_values"], [26082501, 0.35, 8192, "reuse"])

    def test_audio_is_lazily_music3_or_upload_and_uses_source_duration(self):
        router = _node(self.workflow, 95)
        self.assertEqual(router["widgets_values"], ["MiniMax Music 3"])
        input_names = {item["name"] for item in router["inputs"]}
        self.assertIn("music3_candidate_1", input_names)
        self.assertIn("uploaded_audio", input_names)
        self.assertFalse(any(name.startswith("ace_") for name in input_names))
        self.assertEqual(_origin(self.workflow, 95, "music3_candidate_1"), (94, 0))
        self.assertEqual(_origin(self.workflow, 95, "uploaded_audio"), (80, 0))
        self.assertEqual(_origin(self.workflow, 153, "duration"), (143, 5))
        self.assertEqual(_origin(self.workflow, 136, "audio"), (153, 0))
        self.assertEqual(_origin(self.workflow, 146, "master_audio"), (153, 0))

    def test_native_single_pass_or_four_lazy_h3_lanes_are_fully_wired(self):
        expected = {
            "prompt": 4,
            "start_index": 5,
            "duration": 6,
            "length": 7,
            "prompt_1": 9,
            "start_index_1": 10,
            "duration_1": 11,
            "length_1": 12,
            "prompt_2": 14,
            "start_index_2": 15,
            "duration_2": 16,
            "length_2": 17,
            "prompt_3": 19,
            "start_index_3": 20,
            "duration_3": 21,
            "length_3": 22,
        }
        for name, slot in expected.items():
            self.assertEqual(_origin(self.workflow, 136, name), (145, slot))
        self.assertEqual(_origin(self.workflow, 136, "treatment_h3_plan_json"), (145, 0))
        self.assertEqual(_origin(self.workflow, 136, "treatment_json"), (144, 0))
        for lane, input_name in enumerate(
            ("lane_1_images", "lane_2_images", "lane_3_images", "lane_4_images")
        ):
            self.assertEqual(_origin(self.workflow, 146, input_name), (136, lane))

    def test_quick_h3_megapixel_selector_preserves_the_proven_default_and_cache(self):
        resolution = _node(self.workflow, 162)
        self.assertEqual(resolution["type"], "ResolutionSelector")
        self.assertEqual(
            resolution["widgets_values"],
            ["9:16 (Portrait Widescreen)", 0.4, 32],
        )
        self.assertIn("change megapixels", resolution["title"])
        self.assertEqual(_origin(self.workflow, 136, "width"), (162, 0))
        self.assertEqual(_origin(self.workflow, 136, "height"), (162, 1))

        # Reference preparation remains cache-stable while only H3 raster cost changes.
        asset_prep = _node(self.workflow, 84)
        self.assertEqual(asset_prep["widgets_values"][:2], [480, 864])
        self.assertNotIn(
            "generation_width", {item["name"] for item in asset_prep["inputs"]}
        )
        self.assertNotIn(
            "generation_height", {item["name"] for item in asset_prep["inputs"]}
        )

    def test_treatment_relay_is_plan_bound_and_hard_cut_aware(self):
        subgraphs = self.workflow["definitions"]["subgraphs"]
        self.assertEqual(len(subgraphs), 1)
        lane = subgraphs[0]
        self.assertEqual(lane["id"], migration.LANE_SUBGRAPH_UUID)
        self.assertEqual(
            {item["name"] for item in lane["inputs"]}.intersection(
                {"treatment_h3_plan_json", "treatment_json"}
            ),
            {"treatment_h3_plan_json", "treatment_json"},
        )
        artifacts = [
            node
            for node in lane["nodes"]
            if node["type"] == "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1"
        ]
        gates = [
            node
            for node in lane["nodes"]
            if node["type"] == "DiffusionGemmaAdvertisementTreatmentRelayGateV1"
        ]
        self.assertEqual(len(artifacts), 3)
        self.assertEqual(len(gates), 3)
        for node in artifacts:
            self.assertEqual(
                [item["name"] for item in node["inputs"][:3]],
                ["lane_images", "treatment_h3_plan_json", "treatment_json"],
            )
        for node in gates:
            self.assertEqual(
                [item["name"] for item in node["inputs"][:3]],
                ["relay_artifact_json", "treatment_h3_plan_json", "treatment_json"],
            )

    def test_finisher_overlays_the_master_instead_of_replacing_the_tail(self):
        self.assertEqual(_origin(self.workflow, 146, "treatment_json"), (144, 0))
        self.assertEqual(_origin(self.workflow, 146, "treatment_h3_plan_json"), (145, 0))
        self.assertEqual(_origin(self.workflow, 147, "master_images"), (146, 0))
        self.assertEqual(_origin(self.workflow, 148, "images"), (147, 0))
        self.assertEqual(_origin(self.workflow, 148, "audio"), (146, 1))
        marker = self.workflow["extra"][migration.MARKER]
        self.assertFalse(marker["generated_tail_replaced"])
        self.assertFalse(marker["fixed_campaign_palette"])

    def test_recovered_glowbloom_prose_preset_is_exactly_source_backed(self):
        api = json.loads(GLOWBLOOM_API.read_text(encoding="utf-8"))
        recovered = api["177"]["inputs"]["value"]
        preset = GLOWBLOOM.read_text(encoding="utf-8").rstrip("\r\n")
        self.assertEqual(preset, recovered)
        self.assertIn("BRIGHTEN THE IN-BETWEEN", preset)
        self.assertIn("Use exactly 8 shots", preset)


if __name__ == "__main__":
    unittest.main()
