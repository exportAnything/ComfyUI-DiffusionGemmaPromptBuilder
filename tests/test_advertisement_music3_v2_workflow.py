from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "examples" / "16_minimax_h3_ref2va_advertisement_music3_v1.json"
V2 = ROOT / "examples" / "17_minimax_h3_ref2va_advertisement_music3_v2_organized.json"
V6 = ROOT / "examples" / "15_minimax_h3_ref2va_music_video_v6.json"
V1_SHA256 = "fe1bc0ff2212624289f5788ff3ba2cbc966845e40ee2610d7356f718fb00e801"
V2_SHA256 = "bf12380f97d8b579c07f6bcad56673e677e2bc97532ee1ee4976928fd1cb92e8"
V6_SHA256 = "ffc21c141624d99232d8d9ee7c09d1379d0754d4d23811b63c6cdab23417b230"
ORGANIZED_V1_SOURCE_SHA256 = "fe1bc0ff2212624289f5788ff3ba2cbc966845e40ee2610d7356f718fb00e801"


SPEC = importlib.util.spec_from_file_location(
    "advertisement_music3_v2_migration",
    ROOT / "tools" / "migrate_advertisement_music3_v2.py",
)
if SPEC is None or SPEC.loader is None:  # pragma: no cover
    raise RuntimeError("Could not load Advertisement v2 migration module.")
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


class AdvertisementMusic3V2WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = json.loads(V2.read_text(encoding="utf-8"))

    def test_artifact_and_immutable_known_good_hashes(self):
        self.assertEqual(_sha(V2), V2_SHA256)
        self.assertEqual(_sha(V1), V1_SHA256)
        self.assertEqual(_sha(V6), V6_SHA256)
        migration.validate(self.workflow, ORGANIZED_V1_SOURCE_SHA256)

    def test_fresh_identity_and_source_lineage(self):
        self.assertEqual(self.workflow["id"], migration.WORKFLOW_UUID)
        self.assertEqual(self.workflow["revision"], 1)
        marker = self.workflow["extra"][migration.MARKER]
        self.assertEqual(marker["version"], 2)
        self.assertEqual(
            marker["source_workflow_file_sha256"],
            ORGANIZED_V1_SOURCE_SHA256,
        )
        self.assertTrue(marker["source_workflow_is_never_overwritten"])
        self.assertTrue(marker["workflow_uuid_is_fresh"])

    def test_visible_pass_target_is_separate_from_native_cap_and_hard_ceiling(self):
        controls = _node(self.workflow, 129)
        self.assertEqual(
            controls["type"], "DiffusionGemmaAdvertisementWorkflowControlsV2"
        )
        self.assertEqual(
            controls["widgets_values"],
            ["30 seconds", 8, "Natural / audio-led sync", 10.0],
        )
        self.assertEqual(controls["outputs"][14]["name"], "max_h3_lane_seconds")
        self.assertEqual(
            controls["outputs"][18]["name"], "max_h3_native_shot_seconds"
        )
        self.assertEqual(
            controls["outputs"][19]["name"],
            "h3_generation_pass_target_seconds",
        )
        self.assertEqual(_origin(self.workflow, 45, "max_h3_shot_seconds"), (129, 14))
        self.assertEqual(
            _origin(self.workflow, 102, "max_h3_native_shot_seconds"),
            (129, 18),
        )
        self.assertEqual(
            _origin(self.workflow, 102, "h3_generation_pass_target_seconds"),
            (129, 19),
        )

    def test_director_palette_and_end_card_are_fully_automatic(self):
        self.assertEqual(_origin(self.workflow, 43, "user_prompt"), (140, 0))
        self.assertEqual(_origin(self.workflow, 45, "creative_brief"), (140, 0))
        self.assertEqual(
            _origin(self.workflow, 112, "art_direction_contract_json"),
            (141, 0),
        )
        request = _node(self.workflow, 140)
        compiler = _node(self.workflow, 141)
        end_card = _node(self.workflow, 112)
        self.assertEqual(request.get("widgets_values"), [])
        self.assertEqual(compiler.get("widgets_values"), [])
        self.assertEqual(end_card.get("widgets_values"), [720, 1280])
        names = {item["name"] for item in end_card["inputs"]}
        self.assertFalse(
            names.intersection({"background_color", "brand_color", "accent_color"})
        )

    def test_blocked_h3_branch_has_a_visible_friendly_status(self):
        status_preview = _node(self.workflow, 142)
        self.assertEqual(_origin(self.workflow, 142, "source"), (6, 1))
        self.assertIn("H3 BRANCH STATUS", status_preview["title"])
        self.assertEqual(_origin(self.workflow, 133, "source"), (5, 4))

    def test_native_cut_planner_has_no_ghost_json_widgets_and_relay_is_stronger(self):
        planner = _node(self.workflow, 104)
        self.assertEqual(
            planner["type"], "DiffusionGemmaAdvertisementMultiShotPlannerV2"
        )
        self.assertEqual(planner["widgets_values"], ["Natural / audio-led sync"])
        inputs = {item["name"]: item for item in planner["inputs"]}
        self.assertNotIn("widget", inputs["shot_metadata_json"])
        self.assertNotIn("widget", inputs["continuity_policy_json"])
        self.assertEqual(
            inputs["performance_mode"]["widget"]["name"], "performance_mode"
        )
        lane_subgraph = self.workflow["definitions"]["subgraphs"][0]
        relays = [
            node
            for node in lane_subgraph["nodes"]
            if node.get("type") == "DiffusionGemmaAdvertisementRelayArtifact"
        ]
        self.assertEqual(
            [node["widgets_values"] for node in relays],
            [[1, 2, 0.25], [2, 3, 0.25], [3, 4, 0.25]],
        )


if __name__ == "__main__":
    unittest.main()
