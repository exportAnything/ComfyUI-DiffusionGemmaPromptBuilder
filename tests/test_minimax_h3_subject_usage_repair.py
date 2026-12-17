from __future__ import annotations

import importlib.util
import json
import re
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
USAGE_REASON = "minimax_h3_ref_subject_usage_invalid"


def load_nodes_module():
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    package_name = f"diffusiongemma_h3_subject_usage_{uuid.uuid4().hex}"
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


class MiniMaxH3SubjectUsageRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = load_nodes_module()

    @staticmethod
    def failed_prompt() -> str:
        # Saved job 4fb30f7eab6d43b9983537f88205c995 repeated this six-shot
        # candidate through both repairs despite defining all nine subjects.
        return (
            "subject_definitions:\n"
            "<Subject 1>: A massive, towering mushroom cloud rising from a flat horizon under a clear blue sky, <Picture 1>.\n"
            "<Subject 2>: Tactical soldiers in dark gear, helmets, and masks, firing assault rifles with visible muzzle flashes, <Picture 2>.\n"
            "<Subject 3>: A woman with long dark hair standing before a swirling, glowing red energy vortex, <Picture 3>.\n"
            "<Subject 4>: An older politician in a dark suit speaking at a podium in front of a neoclassical government building, <Picture 4>.\n"
            "<Subject 5>: A man with clown-style makeup and a purple suit sitting at a table with a city skyline at night, <Picture 5>.\n"
            "<Subject 6>: A rugged, bearded man with intense, glowing eyes looking forward in extreme close-up, <Picture 6>.\n"
            "<Subject 7>: A dense crowd of protesters on a city street holding signs that say 'SUPERMAN BE NOT GOD!', <Picture 7>.\n"
            "<Subject 8>: A superhero in a blue and red suit carrying a woman through the atmosphere above Earth, <Picture 8>.\n"
            "<Subject 9>: Two male news anchors at a desk with a digital graphic reading 'DO WE NEED SUPERMEN?', <Picture 9>.\n\n"
            "summary:\n"
            "[reference generation] The video is a dramatic teaser trailer for a superhero movie, cutting between scenes of global upheaval, political unrest, and superhuman action based on the provided reference images.\n\n"
            "retention_analysis:\n"
            "<Subject 1>: fully_preserved - the mushroom cloud geometry and environment remain.\n"
            "<Subject 2>: partially_preserved - tactical gear and muzzle flash effects transferred.\n"
            "<Subject 3>: partially_preserved - the woman and red energy vortex composition.\n"
            "<Subject 4>: partially_preserved - the politician and government building setting.\n"
            "<Subject 5>: partially_preserved - the clown-faced character and city background lighting.\n"
            "<Subject 6>: fully_preserved - the close-up facial detail and glowing eye effect.\n"
            "<Subject 7>: partially_preserved - the crowd and specific sign text.\n"
            "<Subject 8>: fully_preserved - the superhero character and atmospheric environment.\n"
            "<Subject 9>: partially_preserved - the news anchors and digital broadcast graphic.\n\n"
            "detailed_description:\n"
            "The video is a high-contrast, cinematic teaser trailer utilizing deep shadows, sharp focus, and a rhythmic edit of escalating tension. [Shot 1] A massive mushroom cloud <Subject 1> swells upward into the sky over a golden grassy plain, its billowing texture filling the frame. The camera slowly zooms in on the scale of the explosion.\n"
            "[Shot 2] At 00:02.000, the shot cuts to: tactical soldiers <Subject 2> advance through a dark corridor, their rifles barking as orange flashes illuminate the smoke. The camera uses a handheld tracking motion to follow the lead soldier.\n"
            "[Shot 3] At 00:04.000, the shot cuts to: a woman <Subject 3> stands paralyzed as a violent red energy vortex pulses in front of her. The camera performs a slow orbit around her, revealing the swirling light.\n"
            "[Shot 4] At 00:06.000, the shot cuts to: a politician <Subject 4> speaks urgently at a podium, his expression stern against the backdrop of columns. The camera remains locked-off in a stable view.\n"
            "[Shot 5] At 00:08.000, the shot cuts to: a close-up of <Subject 6> reveals his eyes glowing with internal fire as he stares intensely. The camera executes a slow push-in toward his face.\n"
            "[Shot 6] At 00:09.500, the shot cuts to: the superhero <Subject 8> soars through the clouds, the Earth's curve visible below. The camera pans rapidly alongside him to capture the speed of flight.\n\n"
            "overall_soundscape:\n"
            "Deep cinematic thuds, the low hum of the energy vortex, and the roar of a chanting crowd.\n\n"
            "non_diegetic_music:\n"
            "A tense, driving orchestral score with heavy brass and fast synth percussion that builds to a sudden silence."
        )

    @staticmethod
    def user_prompt() -> str:
        return "Create a cinematic superhero teaser trailer using all nine reference images."

    @staticmethod
    def manifest() -> str:
        return "\n".join(
            f"<Picture {index}>: ordered visual reference; preserve its requested subject, appearance, and scene."
            for index in range(1, 10)
        )

    def sections(self, prompt: str | None = None) -> dict[str, str]:
        sections = self.nodes._minimax_h3_ref_sections(prompt or self.failed_prompt())
        self.assertIsNotNone(sections)
        return sections

    def repaired_timeline(self) -> str:
        detailed = self.sections()["detailed_description"]
        opening, first_shot = detailed.split("[Shot 1]", 1)
        shots = re.split(r"\n\[Shot \d+\]", first_shot)
        bodies = [re.sub(r"^\s*At \d{2}:\d{2}\.\d{3},\s*", "", body).strip() for body in shots]
        bodies.insert(
            4,
            "the shot cuts to: <Subject 5> sits at a table in a purple suit, his clown-style makeup sharply visible against the city skyline at night. The camera holds a steady medium shot of his seated posture.",
        )
        bodies.insert(
            6,
            "the shot cuts to: <Subject 7> fills a city street with protesters holding signs that read 'SUPERMAN BE NOT GOD!'. The camera tracks slowly along the dense crowd, keeping the signs legible.",
        )
        bodies.append(
            "the shot cuts to: <Subject 9>, two male news anchors, sit at a desk beneath the digital graphic 'DO WE NEED SUPERMEN?'. The camera remains locked in a frontal two-shot as both anchors settle facing forward."
        )
        return opening + "\n".join(
            f"[Shot {index}] " + (f"At 00:{index - 1:02d}.000, " if index > 1 else "") + body
            for index, body in enumerate(bodies, start=1)
        )

    def response(self, timeline: str | None = None) -> str:
        return json.dumps({"detailed_description": timeline or self.repaired_timeline()})

    def test_exact_failed_history_reports_only_subjects_5_7_and_9(self) -> None:
        gaps = self.nodes._minimax_h3_ref_subject_usage_gaps(self.failed_prompt())
        self.assertEqual([gap["subject"] for gap in gaps], ["<Subject 5>", "<Subject 7>", "<Subject 9>"])
        definitions = dict(self.nodes._minimax_h3_ref_definition_items(self.sections()["subject_definitions"]))
        for gap in gaps:
            self.assertEqual(gap["missing_from"], ["detailed_description"])
            self.assertEqual(gap["definition"], definitions[gap["subject"]])

    def test_style_opening_does_not_satisfy_timeline_coverage(self) -> None:
        sections = self.sections()
        sections["detailed_description"] = (
            "<Subject 5>, <Subject 7>, and <Subject 9> retain the cinematic visual style. "
            + sections["detailed_description"]
        )
        self.assertEqual(
            self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response(sections["detailed_description"])),
            "",
        )

    def test_tag_only_shot_does_not_restore_the_missing_scenes(self) -> None:
        timeline = self.sections()["detailed_description"] + "\n[Shot 7] At 00:09.750, <Subject 5>, <Subject 7>, <Subject 9>."
        self.assertEqual(self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response(timeline)), "")

    def test_bare_tag_list_appended_to_an_existing_shot_is_rejected(self) -> None:
        original = self.sections()["detailed_description"]
        for separator, labels in (
            (" ", "<Subject 5>, <Subject 7>, <Subject 9>."),
            ("\n", "<Subject 5> and <Subject 7> or <Subject 9>."),
            ("; ", "<Subject 5>, <Subject 7>, <Subject 9>."),
        ):
            with self.subTest(separator=separator, labels=labels):
                timeline = original.rstrip(".") + ("." if separator != "; " else "") + separator + labels
                self.assertEqual(
                    self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response(timeline)),
                    "",
                )

    def test_short_grouped_subject_action_remains_a_valid_coverage_repair(self) -> None:
        timeline = self.sections()["detailed_description"] + " <Subject 5> watches <Subject 7> and <Subject 9>."
        repaired = self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response(timeline))
        self.assertTrue(repaired)
        self.assertEqual(self.nodes._minimax_h3_ref_subject_usage_gaps(repaired), [])

    def test_missing_retention_row_is_reported_separately(self) -> None:
        sections = self.sections()
        sections["retention_analysis"] = "\n".join(
            row for row in sections["retention_analysis"].splitlines() if not row.startswith("<Subject 5>:")
        )
        gaps = self.nodes._minimax_h3_ref_subject_usage_gaps(self.nodes._rebuild_minimax_h3_ref_prompt(sections))
        self.assertEqual(set(gaps[0]["missing_from"]), {"retention_analysis", "detailed_description"})

    def test_retention_repairs_request_and_merge_only_the_missing_sections(self) -> None:
        for timeline_missing in (False, True):
            with self.subTest(timeline_missing=timeline_missing):
                sections = self.sections()
                complete_retention = sections["retention_analysis"]
                sections["retention_analysis"] = "\n".join(
                    row for row in complete_retention.splitlines() if not row.startswith("<Subject 5>:")
                )
                if not timeline_missing:
                    sections["detailed_description"] = self.repaired_timeline()
                candidate = self.nodes._rebuild_minimax_h3_ref_prompt(sections)
                gaps = self.nodes._minimax_h3_ref_subject_usage_gaps(candidate)
                fields = {"retention_analysis"}
                replacement = {"retention_analysis": complete_retention}
                if timeline_missing:
                    fields.add("detailed_description")
                    replacement["detailed_description"] = self.repaired_timeline()
                else:
                    self.assertEqual(len(gaps), 1)
                    self.assertEqual(gaps[0]["subject"], "<Subject 5>")
                    self.assertEqual(gaps[0]["missing_from"], ["retention_analysis"])
                self.assertEqual({field for gap in gaps for field in gap["missing_from"]}, fields)
                instructions = self.nodes._build_minimax_h3_refinement_prompt(
                    self.user_prompt(), candidate, 10.0, "auto_scene_audio", [USAGE_REASON], "ref2va", self.manifest()
                )
                output_shape = json.loads(
                    instructions.rsplit(self.nodes.FINAL_JSON_OPEN, 1)[1].split(self.nodes.FINAL_JSON_CLOSE, 1)[0]
                )
                self.assertEqual(set(output_shape), fields)
                repaired = self.nodes._apply_minimax_h3_subject_usage_repair(candidate, json.dumps(replacement))
                self.assertTrue(repaired)
                repaired_sections = self.sections(repaired)
                for field, value in sections.items():
                    self.assertEqual(repaired_sections[field], replacement.get(field, value).strip())
                self.assertEqual(self.nodes._minimax_h3_ref_subject_usage_gaps(repaired), [])
                self.assertEqual(
                    self.nodes._apply_minimax_h3_subject_usage_repair(candidate, self.response()),
                    "",
                )

    def test_targeted_merge_keeps_all_other_section_values_and_source_bindings(self) -> None:
        repaired = self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response())
        self.assertTrue(repaired)
        original_sections = self.sections()
        repaired_sections = self.sections(repaired)
        for field, value in original_sections.items():
            if field != "detailed_description":
                with self.subTest(field=field):
                    self.assertEqual(repaired_sections[field], value)
        self.assertEqual(repaired_sections["detailed_description"], self.repaired_timeline().strip())
        self.assertEqual(self.nodes._minimax_h3_ref_subject_usage_gaps(repaired), [])
        for text in ("purple suit", "city skyline at night", "SUPERMAN BE NOT GOD!", "DO WE NEED SUPERMEN?"):
            self.assertIn(text, repaired_sections["detailed_description"])

    def test_unchanged_partial_or_malformed_replies_are_rejected(self) -> None:
        initial_timeline = self.sections()["detailed_description"]
        incomplete = self.repaired_timeline().split("[Shot 9]", 1)[0]
        for response in (
            self.response(initial_timeline),
            self.response(incomplete),
            "{}",
            '{"detailed_description":',
            json.dumps({"detailed_description": None}),
            json.dumps({"detailed_description": [self.repaired_timeline()]}),
        ):
            with self.subTest(response=response[:80]):
                self.assertEqual(self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), response), "")

    def test_reply_cannot_replace_definitions_retention_or_audio_to_evade_coverage(self) -> None:
        for field, replacement in (
            ("subject_definitions", "<Subject 1>: Only one subject from <Picture 1>."),
            ("retention_analysis", "<Subject 1>: fully_preserved - only subject remaining."),
            ("overall_soundscape", "N/A"),
            ("non_diegetic_music", "N/A"),
            ("metadata", {}),
            ("minimax_h3_prompt", self.failed_prompt()),
        ):
            with self.subTest(field=field):
                response = json.dumps({"detailed_description": self.repaired_timeline(), field: replacement})
                self.assertEqual(self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), response), "")

    def test_reply_cannot_introduce_undefined_subject_or_asset_tags(self) -> None:
        for tag in ("<Subject 10>", "<Picture 10>", "<Video 1>", "<Audio 1>"):
            with self.subTest(tag=tag):
                timeline = self.repaired_timeline() + f" The camera holds on {tag}."
                self.assertEqual(self.nodes._apply_minimax_h3_subject_usage_repair(self.failed_prompt(), self.response(timeline)), "")

    def test_prompt_names_missing_subjects_and_requests_only_the_failed_section(self) -> None:
        prompt = self.nodes._build_minimax_h3_refinement_prompt(
            self.user_prompt(), self.failed_prompt(), 10.0, "auto_scene_audio", [USAGE_REASON], "ref2va", self.manifest()
        )
        for gap in self.nodes._minimax_h3_ref_subject_usage_gaps(self.failed_prompt()):
            self.assertIn(gap["subject"], prompt)
            self.assertIn(gap["definition"], prompt)
        self.assertIn('"detailed_description"', prompt)
        self.assertNotIn('"minimax_h3_prompt":', prompt)
        self.assertRegex(prompt.lower(), r"(?:visible|visual).*(?:shot|action)|(?:shot|action).*(?:visible|visual)")

    def test_other_refinement_paths_keep_the_existing_output_contract(self) -> None:
        for mode, reasons, native in (
            ("ref2va", [USAGE_REASON, "minimax_h3_shot_camera_unspecified"], False),
            ("t2va", [USAGE_REASON], False),
            ("ref2va", [USAGE_REASON], True),
        ):
            with self.subTest(mode=mode, reasons=reasons, native=native):
                prompt = self.nodes._build_minimax_h3_refinement_prompt(
                    self.user_prompt(), self.failed_prompt(), 10.0, "auto_scene_audio", reasons,
                    mode, self.manifest(), native_prompt_only=native,
                )
                if native:
                    self.assertIn("Begin directly with subject_definitions:", prompt)
                else:
                    self.assertIn('"minimax_h3_prompt":', prompt)

    def test_targeted_prompt_keeps_configured_or_requested_six_shots_binding(self) -> None:
        for selector, brief in (
            ("6", self.user_prompt()),
            ("auto", self.user_prompt() + " Use exactly six shots."),
            ("6", self.user_prompt() + " Use exactly 6 shots."),
        ):
            with self.subTest(selector=selector, brief=brief):
                prompt = self.nodes._build_minimax_h3_refinement_prompt(
                    brief, self.failed_prompt(), 10.0, "auto_scene_audio", [USAGE_REASON],
                    "ref2va", self.manifest(), minimax_h3_shot_count=selector,
                )
                self.assertIn("Keep exactly 6 shots", prompt)
                self.assertIn("without changing the required count", prompt)
                self.assertNotIn("Shot count is automatic", prompt)
                self.assertNotIn("add shots", prompt)

    def test_stagecraft_reference_label_handoff_does_not_request_one_shot(self) -> None:
        labels = [
            "Mushroom cloud", "Tactical soldiers", "Woman at a red vortex", "Politician at a podium",
            "Clown at a table", "Man with glowing eyes", "Street protesters", "Superhero carrying a woman", "News anchors",
        ]
        handoff = (
            "\n\nUser reference labels (in reference image order):\n"
            + "\n".join(f"<Picture {index}>: {label}" for index, label in enumerate(labels, 1))
            + "\nUse these as user-provided descriptions. Explicit reference notes take precedence if they conflict. "
            "Labels describe references; they do not set the subject count or shot count."
        )
        for brief, expected in ((self.user_prompt(), 0), (self.user_prompt() + " Use exactly six shots.", 6)):
            with self.subTest(expected=expected):
                self.assertEqual(self.nodes._minimax_h3_effective_shot_count(brief + handoff, "auto"), expected)

    def test_gate_names_the_missing_references_in_plain_language(self) -> None:
        with self.assertRaises(ValueError) as raised:
            self.nodes.DiffusionGemmaGenerationGate().gate(
                self.failed_prompt(), False, json.dumps({"blocked_reasons": [USAGE_REASON]})
            )
        message = str(raised.exception)
        self.assertIn("left referenced subjects out", message)
        self.assertIn("shot plan", message)
        self.assertIn("Affected references:", message)
        self.assertNotIn(USAGE_REASON, message)
        for index, description in ((5, "clown-style makeup"), (7, "protesters"), (9, "news anchors")):
            with self.subTest(index=index):
                self.assertIn(f"<Picture {index}>", message)
                self.assertIn(description, message)

    def test_candidate_rank_preserves_partial_subject_coverage_progress(self) -> None:
        sections = self.sections()
        sections["detailed_description"] = self.repaired_timeline().split("[Shot 9]", 1)[0]
        improved = self.nodes._rebuild_minimax_h3_ref_prompt(sections)
        rank = self.nodes._minimax_h3_refinement_candidate_rank
        initial_rank = rank(self.failed_prompt(), [USAGE_REASON], True)
        improved_rank = rank(improved, [USAGE_REASON], True)
        self.assertEqual(len(initial_rank), 5)
        self.assertEqual(initial_rank[:4], improved_rank[:4])
        self.assertEqual(initial_rank[-1], 3)
        self.assertEqual(improved_rank[-1], 1)
        self.assertLess(improved_rank, initial_rank)

    def generate_with_responses(self, responses: list[str]):
        context = self.nodes.GemmaContext(
            user_prompt=self.user_prompt(),
            images=None,
            source="minimax_h3_ref2va",
            media_metadata={
                "source": "minimax_h3_ref2va",
                "duration_seconds": 10.0,
                "reference_image_count": 9,
                "minimax_h3_reference_image_batch_count": 9,
                "minimax_h3_reference_manifest": self.manifest(),
                "minimax_h3_expected_subject_count": 0,
            },
        )
        target = self.nodes.TargetProfileConfig(
            target_profile="minimax_h3",
            audio_mode="auto_scene_audio",
            target_duration_seconds=10.0,
            minimax_h3_mode="ref2va",
            minimax_h3_shot_count="auto",
        )
        runtime = self.nodes.RuntimeConfig(
            model_path="unused-local-checkpoint",
            backend="transformers_inprocess",
            dtype="auto",
            quantization="none",
            local_files_only=True,
            unload_policy="unload_after_run",
            max_memory_gb=20.0,
            status={"ready": True, "supports_pixels": False},
        )
        with patch.object(
            self.nodes,
            "_run_backend_for_packet",
            side_effect=[json.dumps({"minimax_h3_prompt": self.failed_prompt()}), *responses],
        ) as backend:
            result = self.nodes._run_generation_packet_legacy(
                runtime, context, target,
                runtime_required=True,
                max_output_chars=20_000,
                manage_unload=False,
                max_refinement_attempts_override=2,
            )
        return result, backend.call_count

    def test_generator_merges_targeted_reply_and_revalidates_the_complete_prompt(self) -> None:
        result, calls = self.generate_with_responses([self.response()])
        self.assertEqual(calls, 2)
        metadata = result[-1]
        self.assertTrue(metadata["ready_for_generation"], metadata.get("blocked_reasons"))
        self.assertEqual(metadata["blocked_reasons"], [])
        refinement = metadata["minimax_h3_refinement"]
        self.assertTrue(refinement["accepted"])
        self.assertEqual(refinement["attempts"][0]["repair_mode"], "subject_usage_sections")
        prompt = result[0]["minimax_h3_prompt"]
        self.assertEqual(self.nodes._minimax_h3_ref_subject_usage_gaps(prompt), [])
        self.assertEqual(self.sections(prompt)["subject_definitions"], self.sections()["subject_definitions"])
        self.assertEqual(
            self.nodes._minimax_h3_prompt_validation_reasons(
                prompt, 10.0, self.user_prompt(), "auto_scene_audio", 20_000,
                "ref2va", self.manifest(), "auto", "auto", 2, "", 0,
            ),
            [],
        )

    def test_repeated_unchanged_replies_stay_blocked_with_original_missing_subject_error(self) -> None:
        unchanged = self.response(self.sections()["detailed_description"])
        result, calls = self.generate_with_responses([unchanged, unchanged])
        self.assertEqual(calls, 3)
        metadata = result[-1]
        self.assertFalse(metadata["ready_for_generation"])
        self.assertEqual(metadata["blocked_reasons"], [USAGE_REASON])
        refinement = metadata["minimax_h3_refinement"]
        self.assertFalse(refinement["accepted"])
        self.assertEqual(len(refinement["attempts"]), 2)
        for attempt in refinement["attempts"]:
            self.assertFalse(attempt["accepted"])
            self.assertEqual(attempt["repair_mode"], "subject_usage_sections")
        prompt = result[0]["minimax_h3_prompt"]
        self.assertEqual(
            [gap["subject"] for gap in self.nodes._minimax_h3_ref_subject_usage_gaps(prompt)],
            ["<Subject 5>", "<Subject 7>", "<Subject 9>"],
        )
        self.assertEqual(self.sections(prompt)["detailed_description"], self.sections()["detailed_description"])
        with self.assertRaises(ValueError) as raised:
            self.nodes.DiffusionGemmaGenerationGate().gate(prompt, metadata["ready_for_generation"], json.dumps(metadata))
        self.assertIn("left referenced subjects out", str(raised.exception))
        for index in (5, 7, 9):
            self.assertIn(f"<Picture {index}>", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
