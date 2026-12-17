from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import advertising_contract_nodes as creative
import advertising_planning_nodes as planning
import production_planning_nodes as legacy


def _upstream(audio_hash: str = "a" * 64) -> tuple[str, str, str, str]:
    campaign = creative.DiffusionGemmaAdvertisementCampaignContract().build(
        "GLOWBLOOM",
        "Sparkling Botanical Water",
        "Yuzu Mint",
        "Trend-aware adults in their twenties",
        "Drive trial and brand recognition",
        "Open something brighter",
        "Find your flavor",
        "[]",
        30.0,
        "9:16",
        3.0,
        '{"primary":"9:16","adaptations":["1:1","16:9"],"cutdowns_seconds":[15,6]}',
        campaign_name="GLOWBLOOM Brighter",
    )[0]
    references = creative.DiffusionGemmaAdvertisementReferenceContract().build(
        creative.REFERENCE_SLOT_POLICIES[0],
        "One adult performer in a cobalt jacket with consistent face, hair, body, and wardrobe.",
        "One slim GLOWBLOOM can with fixed geometry, green-yellow palette, and printed label.",
        "geometry, proportions, material, label placement, green-yellow color system",
        "product contact sheet",
    )[0]
    soundtrack = creative.DiffusionGemmaAdvertisementSoundtrackContract().build(
        "Instrumental",
        "bright indie electronic pop with a tactile human groove",
        "optimistic, stylish, lightly playful",
        "dry drums, bass guitar, hand percussion, glassy synth accents",
        30.0,
        108.0,
        "4",
        "unknown",
        "",
        "None",
    )[0]
    project = legacy.DiffusionGemmaProjectMasterContract().build(
        "Create the contracted GLOWBLOOM advertisement.",
        30.0,
        "9:16",
        audio_hash,
        "",
        0.0,
        30.0,
        "MiniMax H3 Ref2VA",
        '{"primary":"9:16","adaptations":["1:1","16:9"],"cutdowns_seconds":[15,6]}',
        15.0,
    )[0]
    return campaign, references, soundtrack, project


def _contract(
    maximum_native: float = 5.0,
    pass_target: float = 10.0,
) -> str:
    campaign, references, soundtrack, project = _upstream()
    return planning.AdvertisementMasterContractV2().build(
        campaign,
        references,
        soundtrack,
        project,
        "1" * 64,
        "2" * 64,
        "3" * 64,
        "a" * 64,
        8,
        "relay_continuity",
        maximum_native,
        pass_target,
    )[0]


def _prompt(starts: list[float]) -> str:
    blocks = []
    for index, start in enumerate(starts, start=1):
        timestamp = "" if index == 1 else f"At {int(start // 60):02d}:{start % 60:06.3f}, "
        blocks.append(
            f"[Shot {index}] {timestamp}<Subject 1> performs a coherent commercial action with "
            f"<Subject 2> while the camera follows a physically continuous campaign treatment."
        )
    return """subject_definitions:
<Subject 1>: the same performer jointly defined by <Picture 1> and <Picture 2>.
<Subject 2>: the same beverage package defined by <Picture 3>.

summary:
A colorful beverage advertisement follows one performer and one governed product package.

retention_analysis:
<Subject 1>: fully_preserved - face, hair, body, and wardrobe remain the same.
<Subject 2>: fully_preserved - package geometry, material, colors, and label remain the same.
<Audio 1>: reference - exact campaign soundtrack and timing authority.

detailed_description:
End-card palette uses background #102A43; brand copy #FFFFFF; accent #B8FF5A.
Bright live-action commercial photography with one coherent lens and lighting treatment.
""" + "\n".join(blocks) + """

overall_soundscape:
The supplied <Audio 1> remains the exact soundtrack authority.

non_diegetic_music:
Use the supplied <Audio 1> without inventing a replacement song."""


def _plan(prompt: str) -> tuple[str, tuple]:
    contract = _contract()
    defaults = planning.AdvertisementPlanningDefaultsV2().build(contract)
    result = planning.AdvertisementMultiShotPlannerV2().plan(
        contract,
        prompt,
        defaults[0],
        defaults[1],
        "Natural / audio-led sync",
    )
    return contract, result


class AdvertisementV2PlanningTests(unittest.TestCase):
    def test_master_separates_native_cap_from_generation_pass_ceiling(self):
        contract = json.loads(_contract())
        h3 = contract["h3_planning"]
        self.assertEqual(h3["maximum_native_shot_seconds"], 5.0)
        self.assertEqual(h3["maximum_lane_seconds"], 15.0)
        self.assertEqual(h3["minimum_generation_lane_count"], 2)
        self.assertEqual(h3["preferred_generation_pass_seconds"], 10.0)
        self.assertEqual(h3["preferred_generation_lane_count"], 3)
        self.assertEqual(h3["generation_lane_count"], 3)
        self.assertEqual(h3["maximum_generation_lane_count"], 4)
        self.assertEqual(h3["lane_count_authority"], "advertisement_multishot_planner_v2_native_boundaries")

    def test_attempt_timestamps_choose_three_balanced_native_aligned_lanes(self):
        starts = [0.0, 4.0, 8.5, 13.0, 17.5, 22.0, 25.5, 28.0]
        _contract_json, result = _plan(_prompt(starts))
        plan = json.loads(result[0])
        self.assertEqual(result[3], 3)
        self.assertEqual(
            plan["boundary_selection"]["selected_boundaries_seconds"],
            [0.0, 8.5, 17.5, 30.0],
        )
        self.assertEqual(
            [lane["duration_seconds"] for lane in plan["lanes"]],
            [8.5, 9.0, 12.5],
        )
        flattened = [value for lane in plan["lanes"] for value in lane["source_native_shot_indices"]]
        self.assertEqual(flattened, list(range(1, 9)))
        self.assertTrue(all(not lane["source_shot_continuation_at_lane_start"] for lane in plan["lanes"]))
        self.assertFalse(plan["boundary_selection"]["retimed_native_timestamps"])
        self.assertIn("Retained relay exit", plan["lanes"][0]["prompt"])
        self.assertIn("Picture 4 continuity opening", plan["lanes"][1]["prompt"])
        self.assertEqual(plan["lanes"][0]["exit_state"], plan["lanes"][1]["entry_state"])
        self.assertNotIn("lane 1 exit campaign composition", result[4])

    def test_exact_fifteen_second_cut_still_prefers_three_continuity_passes(self):
        _contract_json, result = _plan(
            _prompt([0.0, 4.0, 8.0, 11.0, 15.0, 19.0, 23.0, 27.0])
        )
        plan = json.loads(result[0])
        self.assertEqual(result[3], 3)
        self.assertEqual(
            plan["boundary_selection"]["selected_boundaries_seconds"],
            [0.0, 8.0, 19.0, 30.0],
        )
        self.assertEqual(
            [lane["duration_seconds"] for lane in plan["lanes"]],
            [8.0, 11.0, 11.0],
        )

    def test_fifteen_second_pass_target_can_restore_two_pass_speed_mode(self):
        contract = _contract(pass_target=15.0)
        defaults = planning.AdvertisementPlanningDefaultsV2().build(contract)
        result = planning.AdvertisementMultiShotPlannerV2().plan(
            contract,
            _prompt([0.0, 4.0, 8.0, 11.0, 15.0, 19.0, 23.0, 27.0]),
            defaults[0],
            defaults[1],
            "Natural / audio-led sync",
        )
        plan = json.loads(result[0])
        self.assertEqual(result[3], 2)
        self.assertEqual(
            plan["boundary_selection"]["selected_boundaries_seconds"],
            [0.0, 15.0, 30.0],
        )

    def test_native_shot_over_visible_cap_fails_without_retiming(self):
        contract = _contract()
        defaults = planning.AdvertisementPlanningDefaultsV2().build(contract)
        with self.assertRaisesRegex(ValueError, r"Native \[Shot 1\] lasts 6s.*max_h3_native_shot_seconds=5"):
            planning.AdvertisementMultiShotPlannerV2().plan(
                contract,
                _prompt([0.0, 6.0, 9.0, 13.0, 17.0, 21.0, 25.0, 28.0]),
                defaults[0],
                defaults[1],
                "Natural / audio-led sync",
            )


if __name__ == "__main__":
    unittest.main()
