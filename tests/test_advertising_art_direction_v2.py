from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import advertising_contract_nodes as contracts
import advertising_finishing_nodes as finishing
import advertising_planning_nodes as planning
import nodes as director_core
from test_advertising_planning_nodes import build_upstream


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class AdvertisementArtDirectionV2Tests(unittest.TestCase):
    def _system(self, *, colorful_product: bool = True):
        campaign, references, soundtrack, project = build_upstream()
        hero = torch.zeros((1, 96, 64, 3), dtype=torch.float32)
        hero[..., 2] = 0.8
        performer_sheet = torch.zeros_like(hero)
        performer_sheet[..., 0] = 0.7
        product = torch.full_like(hero, 0.5)
        if colorful_product:
            product[..., 0] = 1.0
            product[..., 1] = 0.35
            product[..., 2] = 0.05
        prepared = contracts.DiffusionGemmaAdvertisementReferenceAssetPrep().prepare(
            hero,
            performer_sheet,
            product,
            256,
            256,
            0.5,
            0.6,
            0.25,
        )
        advertisement = planning.AdvertisementMasterContract().build(
            campaign,
            references,
            soundtrack,
            project,
            prepared[3],
            prepared[4],
            prepared[5],
            "a" * 64,
            8,
            "relay_continuity",
        )[0]
        request = contracts.DiffusionGemmaAdvertisementArtDirectionRequestV2().build(
            campaign,
            references,
            5.0,
        )
        return advertisement, request, prepared

    @staticmethod
    def _director_packet(
        palette_lines: list[str] | None = None,
        *,
        after_shot_line: str = "",
        metadata: dict[str, object] | None = None,
    ) -> tuple[str, str]:
        style_opening = "\n".join(palette_lines or [])
        if style_opening:
            style_opening += "\n"
        prompt = (
            "subject_definitions:\n"
            "<Subject 1>: the same governed adult campaign performer.\n"
            "<Subject 2>: the same governed beverage product package.\n\n"
            "summary:\nOne coherent advertisement.\n\n"
            "retention_analysis:\n"
            "<Subject 1>: fully_preserved.\n"
            "<Subject 2>: fully_preserved.\n\n"
            "detailed_description:\n"
            f"{style_opening}"
            "Unified live-action campaign art direction.\n"
            "[Shot 1] <Subject 1> performs the opening commercial action with <Subject 2>.\n"
            f"{after_shot_line}\n\n"
            "overall_soundscape:\nThe supplied soundtrack remains authoritative.\n\n"
            "non_diegetic_music:\nUse the supplied soundtrack."
        )
        packet = canonical(
            {
                "ltx_prompt": "",
                "ideogram_prompt": "",
                "minimax_h3_prompt": prompt,
                "negative_prompt": "",
                "scene_segments": [],
                "metadata": dict(metadata or {"refined": True}),
            }
        )
        repair = canonical(
            {
                "schema": "diffusiongemma.advertisement_director_transport_repair",
                "version": 1,
                "route": "host_final_json_passthrough",
                "repaired_packet_sha256": sha(packet),
                "ready": True,
            }
        )
        return packet, repair

    def test_v2_controls_expose_pass_target_with_automatic_native_cap(self):
        node = contracts.DiffusionGemmaAdvertisementWorkflowControlsV2()
        inputs = node.INPUT_TYPES()["required"]
        self.assertEqual(
            inputs["h3_generation_pass_target_seconds"][1]["default"],
            10.0,
        )
        result = node.resolve(
            "30 seconds",
            8,
            "Natural / audio-led sync",
            10.0,
        )
        self.assertEqual(result[14], 15.0)
        self.assertEqual(result[-2], 5.0)
        self.assertEqual(result[-1], 10.0)
        self.assertEqual(node.RETURN_NAMES[-2], "max_h3_native_shot_seconds")
        self.assertEqual(
            node.RETURN_NAMES[-1],
            "h3_generation_pass_target_seconds",
        )
        self.assertTrue(result[17])

    def test_request_has_no_manual_widgets_and_binds_cadence_and_carrier(self):
        campaign, references, _soundtrack, _project = build_upstream()
        node = contracts.DiffusionGemmaAdvertisementArtDirectionRequestV2()
        required = node.INPUT_TYPES()["required"]
        self.assertTrue(all(options.get("forceInput") for _kind, options in required.values()))
        brief, encoded, _status, ready = node.build(campaign, references, 5.0)
        request = json.loads(encoded)
        identity = dict(request)
        request_sha = identity.pop("request_sha256")
        self.assertEqual(request_sha, sha(canonical(identity)))
        self.assertEqual(request["max_h3_native_shot_seconds"], 5.0)
        self.assertEqual(
            request["palette_carrier_contract"]["location"],
            "minimax_h3_prompt.detailed_description.style_opening",
        )
        self.assertEqual(
            request["palette_carrier_contract"]["line_prefix"],
            "End-card palette uses background",
        )
        self.assertIn("every Director-authored [Shot N] block", brief)
        self.assertIn("End-card palette uses background", brief)
        self.assertEqual(re.findall(r"#[0-9A-F]{6}", brief), [])
        self.assertTrue(ready)

    def test_palette_carrier_cannot_be_misread_as_an_h3_top_level_section(self):
        packet, _repair = self._director_packet(
            [
                "End-card palette uses background #E5E4E2; brand copy #1E3A8A; "
                "accent #F97316."
            ]
        )
        prompt = json.loads(packet)["minimax_h3_prompt"]
        reasons = director_core._minimax_h3_ref2va_validation_reasons(prompt, 30.0)
        self.assertNotIn("minimax_h3_extra_top_level_field", reasons)

        legacy_prompt = prompt.replace(
            "End-card palette uses background",
            "End-card palette: background",
            1,
        )
        legacy_reasons = director_core._minimax_h3_ref2va_validation_reasons(
            legacy_prompt,
            30.0,
        )
        self.assertIn("minimax_h3_extra_top_level_field", legacy_reasons)

    def test_compiler_accepts_only_exact_carrier_and_repairs_contrast(self):
        advertisement, request, prepared = self._system()
        packet, repair = self._director_packet(
            [
                "End-card palette uses background #777777; brand copy #888888; "
                "accent #797979."
            ],
            metadata={"refined": True},
        )
        result = contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
            advertisement,
            packet,
            repair,
            request[1],
            prepared[7],
            prepared[2],
        )
        art = json.loads(result[0])
        identity = dict(art)
        supplied = identity.pop("contract_sha256")
        self.assertEqual(supplied, sha(canonical(identity)))
        self.assertEqual(art["palette_source"], "director_prompt_carrier")
        self.assertEqual(art["palette_carrier_status"], "accepted")
        self.assertGreaterEqual(art["contrast"]["brand_background_ratio"], 4.5)
        self.assertGreaterEqual(art["contrast"]["accent_background_ratio"], 4.5)
        self.assertEqual(
            {row["field"] for row in art["contrast"]["repairs"]},
            {"brand", "accent"},
        )
        self.assertTrue(result[-1])

    def test_missing_or_malformed_carrier_falls_back_to_bound_product_pixels(self):
        advertisement, request, prepared = self._system()
        valid = "End-card palette uses background #10141F; brand copy #FFFFFF; accent #FF6600."
        for palette_lines, after_shot_line, carrier_status in (
            ([], "", "missing_palette_carrier"),
            (
                ["End-card palette uses background #10141f; brand copy #FFFFFF; accent #FF6600."],
                "",
                "invalid_palette_carrier_format_or_location",
            ),
            ([valid, valid], "", "duplicate_palette_carrier"),
            ([], valid, "invalid_palette_carrier_format_or_location"),
        ):
            with self.subTest(carrier_status=carrier_status):
                packet, repair = self._director_packet(
                    palette_lines,
                    after_shot_line=after_shot_line,
                )
                result = contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
                    advertisement,
                    packet,
                    repair,
                    request[1],
                    prepared[7],
                    prepared[2],
                )
                art = json.loads(result[0])
                self.assertEqual(
                    art["palette_source"],
                    "product_accent_neutral_contrast_palette",
                )
                self.assertEqual(art["palette_carrier_status"], carrier_status)
                self.assertRegex(art["palette"]["accent"], r"^#[0-9A-F]{6}$")

    def test_uninformative_product_pixels_use_safe_fallback(self):
        advertisement, request, prepared = self._system(colorful_product=False)
        packet, repair = self._director_packet()
        result = contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
            advertisement,
            packet,
            repair,
            request[1],
            prepared[7],
            prepared[2],
        )
        art = json.loads(result[0])
        self.assertEqual(art["palette_source"], "safe_fallback")
        self.assertEqual(
            art["palette"],
            contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2.SAFE_PALETTE,
        )

    def test_prompt_palette_survives_advertisement_raw_transport_recovery(self):
        advertisement, request, prepared = self._system()
        references = build_upstream()[1]
        source_packet, _unused = self._director_packet(
            [
                "End-card palette uses background #102A43; brand copy #FFFFFF; "
                "accent #B8FF5A."
            ]
        )
        raw_packet = json.loads(source_packet)
        raw_packet["minimax_h3_prompt"] += r"\A"
        raw_inner = json.dumps(raw_packet, ensure_ascii=False, separators=(",", ":"))
        raw_inner = raw_inner.replace(r"\\A", r"\A")
        raw = f"<|final_json|>{raw_inner}<|end_final_json|>"
        grounding = {
            "schema": "dg-grounding-report/1",
            "analysis_status": "not_run",
            "decision": "disabled",
            "would_block": False,
            "grounding_guard_would_block": False,
        }
        host_metadata = {
            "json_parse_valid": False,
            "plain_text_salvage": True,
            "salvage_warning": "invalid JSON was salvaged",
            "json_parse_warning": "model output was invalid JSON",
            "template_used_for_missing_fields": True,
            "used_template_fallback": False,
            "grounding_guard": grounding,
        }
        host_packet = {
            "ltx_prompt": "",
            "ideogram_prompt": "",
            "minimax_h3_prompt": "HOST_FALLBACK",
            "negative_prompt": "",
            "scene_segments": [],
            "metadata": host_metadata,
        }
        repaired = planning.AdvertisementDirectorPacketRepair().repair(
            canonical(host_packet),
            raw,
            canonical(host_metadata),
            "not_run",
            canonical(grounding),
            references,
        )
        repair_report = json.loads(repaired[1])
        self.assertEqual(repair_report["route"], "raw_transport_recovery")
        result = contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
            advertisement,
            repaired[0],
            repaired[1],
            request[1],
            prepared[7],
            prepared[2],
        )
        art = json.loads(result[0])
        self.assertEqual(art["palette_source"], "director_prompt_carrier")
        self.assertEqual(art["palette_carrier_status"], "accepted")
        self.assertEqual(art["palette"]["background"], "#102A43")

    def test_compiler_rejects_stale_request_and_product_pixels(self):
        advertisement, request, prepared = self._system()
        packet, repair = self._director_packet()
        stale = json.loads(request[1])
        stale["max_h3_native_shot_seconds"] = 6.0
        with self.assertRaisesRegex(ValueError, "request_sha256"):
            contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
                advertisement,
                packet,
                repair,
                canonical(stale),
                prepared[7],
                prepared[2],
            )
        changed = prepared[2].clone()
        changed[0, 0, 0, 0] = 1.0 - changed[0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "pixels do not match"):
            contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
                advertisement,
                packet,
                repair,
                request[1],
                prepared[7],
                changed,
            )

    def test_v2_end_card_has_no_color_widgets_and_augments_lineage_report(self):
        advertisement, request, prepared = self._system()
        packet, repair = self._director_packet(
            [
                "End-card palette uses background #10141F; brand copy #FFFFFF; "
                "accent #76F7C5."
            ]
        )
        art_json = contracts.DiffusionGemmaAdvertisementArtDirectionCompilerV2().compile(
            advertisement,
            packet,
            repair,
            request[1],
            prepared[7],
            prepared[2],
        )[0]
        node = finishing.EndCardRendererV2()
        self.assertNotIn("background_color", node.INPUT_TYPES()["required"])
        self.assertNotIn("brand_color", node.INPUT_TYPES()["required"])
        self.assertNotIn("accent_color", node.INPUT_TYPES()["required"])
        first = node.render(advertisement, art_json, 96, 160)
        second = node.render(advertisement, art_json, 96, 160)
        report = json.loads(first[1])
        art = json.loads(art_json)
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertEqual(first[1], second[1])
        self.assertEqual(report["renderer_revision"], 2)
        self.assertTrue(report["automatic_palette"])
        self.assertEqual(
            report["art_direction_contract_sha256"], art["contract_sha256"]
        )
        self.assertEqual(report["palette"], art["palette"])
        report_identity = dict(report)
        report_sha = report_identity.pop("report_sha256")
        self.assertEqual(report_sha, sha(canonical(report_identity)))
        self.assertTrue(first[-1])


if __name__ == "__main__":
    unittest.main()
