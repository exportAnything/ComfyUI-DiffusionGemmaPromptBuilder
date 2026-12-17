from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import advertising_treatment_nodes as treatment


SOLVERA_DESKTOP_PATH = Path(r"C:\Users\danrh\Desktop\cute_is_bold_commercial_prompt.txt")

SOLVERA_FALLBACK = """ultimate prompt:

Create a 15-second, 9:16, 24fps high-impact anime fashion commercial.
THEME:
SOLVÉRA — “KAWAII IS POWER”
0–1s — KAWAII HOOK
Huge text slams in:
“KAWAII!”
Small Japanese text:
“かわいい、爆発。”
1–2.2s — DECORA
Text:
“MORE! MORE!”
2.2–3.3s — HARAJUKU Y2K
Text:
“COLOR ME”
3.3–4.4s — SWEET LOLITA MIX
Text:
“MIX IT UP”
4.4–5.6s — THREE-WAY SPLIT
Large text across all three:
“SWITCH!”
5.6–6.8s — CYBER KAWAII
Text:
“NO RULES”
6.8–7.8s — TYPOGRAPHY EXPLOSION
Huge Japanese typography:
“かわいいは自由。”
7.8–9s — PUNK KAWAII
Text:
“TOO MUCH?”
9–10s — MAXIMUM KAWAII
Text:
“まだ足りない。”
10–11.2s — SILENT BREAK
Pure white background.
11.2–13s — VISUAL EXPLOSION RETURNS
Text:
“HARAJUKU MODE”
13–15s — FINAL HERO
Huge white typography:
“KAWAII”
then
“IS POWER”
Then:
“かわいいは、強い。”
“SOLVÉRA”
“OUT NOW”
Freeze final frame for 0.2s.
MUSIC:
Cute Hyperpop / Harajuku Kawaii Pop, around 150 BPM.
0–5.6s: fast hyperpop
5.6–7.8s: darker cyber section
7.8–10s: maximum intensity
9.9s: complete stop
10–11.2s: bell + footsteps only
11.2s: full beat explodes back
13–15s: “KAWAII / IS POWER” hits sync exactly to the beat
AVOID:
childlike proportions, chibi style, identity drift, weak camera motion, unreadable typography.
FINAL FEEL:
Premium anime fashion campaign.
"""

GLOWBLOOM_PROSE = """Create a polished 30-second vertical 9:16 social advertisement for the fictional
nonalcoholic sparkling botanical beverage GLOWBLOOM YUZU PEAR, aimed at trend-conscious adults.
Campaign idea: BRIGHTEN THE IN-BETWEEN.

Follow one adult performer and the same can through a tactile editorial world. Build a coherent
golden-hour-to-blue-hour progression, but let the Director author the exact shot timeline. Finish
with a 3-second end card; do not infer section boundaries from that finishing duration.

MUSIC:
Instrumental percussive alt-pop at approximately 104 BPM with rubbery bass and hand percussion.
AVOID:
identity drift, replacement packages, alcohol cues, floating campaign typography.
"""


def solvera_prompt() -> str:
    if SOLVERA_DESKTOP_PATH.is_file():
        return SOLVERA_DESKTOP_PATH.read_text(encoding="utf-8")
    return SOLVERA_FALLBACK


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


class AdvertisementTreatmentSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_prompt = solvera_prompt()
        cls.contract = treatment.build_advertisement_treatment_source_contract(cls.raw_prompt)

    def test_solvera_extracts_all_twelve_authored_sections_in_source_order(self) -> None:
        timeline = self.contract["timeline"]
        self.assertEqual(timeline["mode"], "authored_timed_sections")
        self.assertEqual(timeline["section_count"], 12)
        self.assertTrue(timeline["source_contiguous"])
        self.assertTrue(timeline["frame_contiguous"])
        self.assertEqual(timeline["coverage_start_seconds"], 0)
        self.assertEqual(timeline["coverage_end_seconds"], 15)
        self.assertEqual(
            [section["title"] for section in timeline["sections"]],
            [
                "KAWAII HOOK",
                "DECORA",
                "HARAJUKU Y2K",
                "SWEET LOLITA MIX",
                "THREE-WAY SPLIT",
                "CYBER KAWAII",
                "TYPOGRAPHY EXPLOSION",
                "PUNK KAWAII",
                "MAXIMUM KAWAII",
                "SILENT BREAK",
                "VISUAL EXPLOSION RETURNS",
                "FINAL HERO",
            ],
        )
        self.assertEqual(
            [(row["source_start_text"], row["source_end_text"]) for row in timeline["sections"]],
            [
                ("0", "1"),
                ("1", "2.2"),
                ("2.2", "3.3"),
                ("3.3", "4.4"),
                ("4.4", "5.6"),
                ("5.6", "6.8"),
                ("6.8", "7.8"),
                ("7.8", "9"),
                ("9", "10"),
                ("10", "11.2"),
                ("11.2", "13"),
                ("13", "15"),
            ],
        )
        self.assertEqual(
            [(row["start_frame"], row["end_frame_exclusive"]) for row in timeline["sections"]],
            [
                (0, 24),
                (24, 53),
                (53, 79),
                (79, 106),
                (106, 134),
                (134, 163),
                (163, 187),
                (187, 216),
                (216, 240),
                (240, 269),
                (269, 312),
                (312, 360),
            ],
        )
        self.assertTrue(timeline["sections"][0]["source_prompt"].startswith("0–1s"))
        self.assertNotIn("MUSIC:", timeline["sections"][-1]["source_prompt"])

    def test_source_clock_values_are_preserved_while_boundaries_snap_half_up(self) -> None:
        report = self.contract["frame_quantization"]
        self.assertEqual(report["policy"], "nearest_frame_half_up")
        self.assertEqual(report["fps"], 24)
        self.assertTrue(report["source_values_preserved"])
        rows = {row["source_seconds_text"]: row for row in report["boundaries"]}
        self.assertEqual(rows["2.2"]["source_seconds"], 2.2)
        self.assertEqual(rows["2.2"]["snapped_frame"], 53)
        self.assertAlmostEqual(rows["2.2"]["snapped_seconds"], 53 / 24, places=8)
        self.assertEqual(rows["11.2"]["snapped_frame"], 269)
        self.assertEqual(rows["15"]["snapped_frame"], 360)

    def test_point_two_second_final_hold_is_represented_as_five_frames(self) -> None:
        report = self.contract["frame_quantization"]
        self.assertEqual(report["hold_cue_count"], 1)
        hold = report["hold_cues"][0]
        self.assertEqual(hold["source_duration_text"], "0.2")
        self.assertEqual(hold["source_duration_seconds"], 0.2)
        self.assertEqual(hold["snapped_frame_count"], 5)
        self.assertAlmostEqual(hold["snapped_duration_seconds"], 5 / 24, places=8)
        self.assertEqual(hold["source_section_id"], "section_12")
        self.assertEqual((hold["start_frame"], hold["end_frame_exclusive"]), (355, 360))

    def test_raw_prompt_and_both_hashes_are_exact_and_tamper_evident(self) -> None:
        contract = self.contract
        self.assertEqual(contract["raw_prompt"], self.raw_prompt)
        self.assertEqual(contract["raw_prompt_chars"], len(self.raw_prompt))
        self.assertEqual(
            contract["raw_prompt_sha256"],
            hashlib.sha256(self.raw_prompt.encode("utf-8")).hexdigest(),
        )
        identity = dict(contract)
        identity.pop("source_contract_sha256")
        self.assertEqual(
            contract["source_contract_sha256"],
            hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest(),
        )
        self.assertEqual(contract["binding"]["required_value"], contract["raw_prompt_sha256"])
        changed = treatment.build_advertisement_treatment_source_contract(self.raw_prompt + "\n")
        self.assertNotEqual(changed["raw_prompt_sha256"], contract["raw_prompt_sha256"])

        tampered = json.loads(canonical_json(contract))
        tampered["raw_prompt"] += " altered"
        with self.assertRaisesRegex(ValueError, "raw_prompt_sha256"):
            treatment.parse_advertisement_treatment_source_contract(canonical_json(tampered))

    def test_every_later_model_treatment_must_bind_the_exact_raw_prompt_sha(self) -> None:
        treatment.require_advertisement_treatment_source_binding(
            {"source_raw_prompt_sha256": self.contract["raw_prompt_sha256"]},
            self.contract,
        )
        with self.assertRaisesRegex(ValueError, "not bound"):
            treatment.require_advertisement_treatment_source_binding(
                {"source_raw_prompt_sha256": "0" * 64},
                self.contract,
            )

    def test_exact_copy_cues_keep_source_spelling_quotes_and_section_windows(self) -> None:
        copy = self.contract["copy"]
        self.assertEqual(copy["authority"], "source_exact_no_rewrite")
        by_text: dict[str, list[dict]] = {}
        for row in copy["cues"]:
            by_text.setdefault(row["text"], []).append(row)
        for expected in (
            "KAWAII IS POWER",
            "KAWAII!",
            "かわいい、爆発。",
            "NO RULES",
            "かわいいは、強い。",
            "SOLVÉRA",
            "OUT NOW",
        ):
            self.assertIn(expected, by_text)
        self.assertEqual(by_text["KAWAII!"][0]["source_text"], "“KAWAII!”")
        self.assertEqual(by_text["KAWAII!"][0]["instruction_source_text"], "Huge text slams in:")
        self.assertEqual(by_text["かわいい、爆発。"][0]["language_candidate"], "ja")
        out_now = by_text["OUT NOW"][0]
        self.assertEqual(out_now["source_section_id"], "section_12")
        self.assertEqual((out_now["start_frame"], out_now["end_frame_exclusive"]), (312, 360))
        self.assertFalse(any(row["text"].startswith("Create a 15-second") for row in copy["cues"]))
        self.assertNotIn("Alternate camera moves:", by_text)

    def test_unquoted_standalone_copy_after_an_explicit_copy_leadin_is_preserved(self) -> None:
        contract = treatment.build_advertisement_treatment_source_contract(
            "Create a 6-second 9:16 24fps advertisement.\n"
            "0–6s — HERO\nCopy:\nPOWER YOUR DAY\nHold the product steady."
        )
        self.assertEqual(contract["copy"]["cue_count"], 1)
        cue = contract["copy"]["cues"][0]
        self.assertEqual(cue["source_kind"], "standalone")
        self.assertEqual(cue["text"], "POWER YOUR DAY")
        self.assertEqual(cue["source_text"], "POWER YOUR DAY")
        self.assertEqual(cue["instruction_source_text"], "Copy:")

    def test_format_candidates_music_and_avoid_blocks_are_source_backed(self) -> None:
        self.assertEqual(
            self.contract["format"],
            {
                "duration_seconds": 15,
                "duration_source_text": "15",
                "duration_source_kind": "authored_duration",
                "duration_source_line": 3,
                "aspect_ratio": "9:16",
                "aspect_source_text": "9:16",
                "aspect_source_kind": "authored_aspect_ratio",
                "aspect_source_line": 3,
                "fps": 24,
                "fps_source_text": "24fps",
                "fps_source_kind": "authored_frame_rate",
                "fps_source_line": 3,
                "total_frames": 360,
            },
        )
        self.assertIn("SOLVÉRA", [row["value"] for row in self.contract["candidates"]["brand"]])
        self.assertIn(
            "KAWAII IS POWER",
            [row["value"] for row in self.contract["candidates"]["campaign"]],
        )
        self.assertTrue(self.contract["music"]["present"])
        self.assertEqual(self.contract["music"]["bpm_candidates"][0]["value"], 150)
        self.assertGreaterEqual(len(self.contract["music"]["timing_cues"]), 7)
        self.assertTrue(self.contract["avoid"]["present"])
        self.assertIn("identity drift", self.contract["avoid"]["directives"])
        self.assertIn("unreadable typography", self.contract["avoid"]["directives"])

    def test_prose_without_ranges_requires_director_authorship_and_invents_no_timeline(self) -> None:
        contract = treatment.build_advertisement_treatment_source_contract(GLOWBLOOM_PROSE)
        self.assertEqual(contract["timeline"]["mode"], "director_authored_required")
        self.assertEqual(contract["timeline"]["section_count"], 0)
        self.assertEqual(contract["timeline"]["sections"], [])
        self.assertIsNone(contract["timeline"]["coverage_start_seconds"])
        self.assertIsNone(contract["timeline"]["coverage_end_seconds"])
        self.assertEqual(contract["format"]["duration_seconds"], 30)
        self.assertEqual(contract["format"]["total_frames"], 720)
        self.assertEqual(contract["format"]["fps"], 24)
        self.assertEqual(
            contract["format"]["fps_source_kind"], "advertisement_workflow_default"
        )
        self.assertEqual(contract["format"]["aspect_ratio"], "9:16")
        self.assertIn(
            "GLOWBLOOM YUZU PEAR",
            [row["value"] for row in contract["candidates"]["brand"]],
        )
        self.assertIn(
            "BRIGHTEN THE IN-BETWEEN.",
            [row["value"] for row in contract["candidates"]["campaign"]],
        )
        self.assertEqual(contract["frame_quantization"]["boundaries"], [])
        self.assertTrue(contract["ready"])

    def test_master_format_is_not_confused_with_later_delivery_adaptations(self) -> None:
        contract = treatment.build_advertisement_treatment_source_contract(
            "Create a 30-second 9:16 24fps advertisement.\n"
            "Also request 16:9 and 1:1 delivery adaptations at 30fps after the master is approved."
        )
        self.assertEqual(contract["format"]["duration_seconds"], 30)
        self.assertEqual(contract["format"]["aspect_ratio"], "9:16")
        self.assertEqual(contract["format"]["fps"], 24)

    def test_conflicting_master_format_and_noncontiguous_timeline_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "conflicting master durations"):
            treatment.build_advertisement_treatment_source_contract(
                "Create a 15-second 9:16 ad.\nRuntime: 30 seconds."
            )
        with self.assertRaisesRegex(ValueError, "conflicting master frame rates"):
            treatment.build_advertisement_treatment_source_contract(
                "Create a 15-second 9:16 24fps ad, with delivery at 30fps."
            )
        with self.assertRaisesRegex(ValueError, "exact 24 fps"):
            treatment.build_advertisement_treatment_source_contract(
                "Create a 15-second 9:16 30fps ad."
            )
        with self.assertRaisesRegex(ValueError, "leaves a gap"):
            treatment.build_advertisement_treatment_source_contract(
                "Create a 2-second, 9:16, 24fps ad.\n"
                "0–1s — FIRST\nOne.\n"
                "1.2–2s — SECOND\nTwo."
            )

    def test_schema_and_comfy_node_surface_are_versioned_and_ready(self) -> None:
        schema = json.loads(
            (ROOT / "schemas" / "advertisement_treatment_source_v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        Draft202012Validator.check_schema(schema)
        errors = list(Draft202012Validator(schema).iter_errors(self.contract))
        self.assertEqual(errors, [])
        node = treatment.DiffusionGemmaAdvertisementTreatmentSourceV1()
        result = node.build(self.raw_prompt)
        self.assertEqual(json.loads(result[0]), self.contract)
        self.assertEqual(result[1], self.raw_prompt)
        self.assertEqual(result[2], self.contract["raw_prompt_sha256"])
        self.assertEqual(result[3], self.contract["source_contract_sha256"])
        self.assertEqual(result[4:], ("authored_timed_sections", 15.0, 24, "9:16", 12, True))
        self.assertIs(
            treatment.NODE_CLASS_MAPPINGS["DiffusionGemmaAdvertisementTreatmentSourceV1"],
            treatment.DiffusionGemmaAdvertisementTreatmentSourceV1,
        )


if __name__ == "__main__":
    unittest.main()
