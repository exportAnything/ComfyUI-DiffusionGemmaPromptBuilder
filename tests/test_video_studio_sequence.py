import asyncio
import json
import copy
from pathlib import Path
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

import av
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import video_studio_sequence as studio
import execution

# The production host imports core ``nodes`` before custom nodes. Mirror that
# binding in unittest discovery, where this package's own nodes.py can have
# already claimed the top-level module name.
execution.nodes = studio.core_nodes


class SequenceTests(unittest.TestCase):
    def setUp(self):
        cuda = mock.patch.object(studio.torch.cuda, "is_initialized", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio_path = self.root / "audio.json"
        self.media = self.root / "song.wav"
        self.media.write_bytes(b"source-waveform")
        self.ref = self.root / "ref.png"
        Image.new("RGB", (32, 64), "red").save(self.ref)
        self.audio = {"schema": "video_studio.audio.v1", "master_path": str(self.media), "guide_path": str(self.media), "delivery_path": str(self.media), "sample_rate": 48000, "sample_count": 180 * 48000, "duration_seconds": 180, "waveform_sha256": "a" * 64, "excerpt_start_sample": 12000, "excerpt_end_sample": 180 * 48000, "approved": True, "performance_mode": "Dance / music sync"}
        studio._atomic_json(self.audio_path, self.audio)
        self.refs = json.dumps([{"path": str(self.ref), "role": "performer"}])

    def plan(self, duration=65, treatment=None):
        return studio.build_sequence(str(self.audio_path), json.dumps(treatment or {"brief": "A dancer performs in a studio."}), self.refs, duration_seconds=duration)

    def test_arbitrary_duration_exact_samples_and_native_grid(self):
        for duration in (1.0, 31.5, 65.0, 120.0):
            plan = self.plan(duration)
            self.assertEqual(sum(s["end_frame"] - s["start_frame"] for s in plan["shots"]), round(duration * 24))
            self.assertEqual(plan["shots"][-1]["audio_end_sample"], 12000 + round(duration * 48000))
            self.assertTrue(all(s["native_frame_count"] % 17 == 5 for s in plan["shots"]))
            if duration > 60:
                self.assertGreater(len(plan["shots"]), 4)
            self.assertFalse(plan["approved"])
            self.assertEqual((plan["width"], plan["height"]), (1920, 1088))

    def test_generation_orientations_survive_planning_and_render_validation(self):
        expected_sizes = {"16:9": (1920, 1088), "9:16": (1088, 1920), "1:1": (1440, 1440), "4:3": (1664, 1248), "3:4": (1248, 1664), "3:2": (1760, 1184), "2:3": (1184, 1760), "21:9": (2208, 960)}
        self.assertEqual(studio.VideoStudioSequencePlan.INPUT_TYPES()["required"]["aspect_ratio"][0], list(expected_sizes))
        for aspect_ratio, dimensions in expected_sizes.items():
            with self.subTest(aspect_ratio=aspect_ratio):
                plan = studio.build_sequence(str(self.audio_path), '{"brief":"Performance"}', self.refs, aspect_ratio=aspect_ratio, duration_seconds=8)
                reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
                reviewed["approved"] = True
                studio._validate_sequence(reviewed, self.audio)
                self.assertEqual((reviewed["width"], reviewed["height"]), dimensions)
                self.assertEqual(reviewed["shots"][-1]["audio_end_sample"], 12000 + 8 * 48000)

    def test_unsupported_generation_orientation_and_dimensions_are_rejected(self):
        for aspect_ratio in ("4:5", "landscape", "", None, []):
            with self.subTest(aspect_ratio=aspect_ratio), self.assertRaisesRegex(ValueError, "supported generation orientation"):
                studio.build_sequence(str(self.audio_path), '{"brief":"Performance"}', self.refs, aspect_ratio=aspect_ratio, duration_seconds=8)
        plan = self.plan(8)
        plan["approved"] = True
        for width, height, fps in ((1920, 1080, 24), (1025, 1024, 24), (1440, 1440, 30), (0, 32, 24), (True, 32, 24)):
            with self.subTest(width=width, height=height, fps=fps), self.assertRaisesRegex(ValueError, "rebuild the shot plan"):
                studio._validate_sequence({**plan, "width": width, "height": height, "fps": fps}, self.audio)

    def test_custom_resolution_preserves_reviewed_prompts_and_audio_clocks(self):
        plan = self.plan(8)
        plan["approved"] = True
        shots = copy.deepcopy(plan["shots"])
        for width, height in ((480, 864), (1024, 1024), (2720, 1536)):
            studio._validate_sequence({**plan, "width": width, "height": height}, self.audio)
            self.assertEqual(plan["shots"], shots)

    def test_director_script_remains_canonical_through_review_and_render_validation(self):
        script = "subject_definitions:\n<Subject 1> is the girl in <Picture 1>.\n\nsummary:\nShe discovers her companion.\n\nretention_analysis:\n<Picture 1> preserves her identity.\n\ndetailed_description:\nCinematic anime. [Shot 1] At 00:00.000 the girl opens her hands to reveal a glowing bunny; the camera slowly dollies inward.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nThe approved song."
        treatment = {"brief": "A magical journey", "director": {"identity": "screenplay_hash"}, "shots": [{"id": "reveal", "duration_seconds": 8, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]}
        plan = self.plan(8, treatment)
        self.assertEqual(plan["director"], treatment["director"])
        self.assertEqual(plan["shots"][0]["authored_prompt"], script.replace("[Shot 1] At 00:00.000 ", "[Shot 1] "))
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(reviewed, studio.compile_reviewed_shots(reviewed, str(self.audio_path)))
        self.assertEqual(reviewed["shots"][0]["prompt"], plan["shots"][0]["prompt"])
        reviewed["approved"] = True
        before = reviewed["shots"][0]["prompt"]
        studio._validate_sequence(reviewed, self.audio)
        self.assertEqual(reviewed["shots"][0]["prompt"], before)
        mode, fields, sections = studio._section_map(before)
        self.assertEqual((mode, len(fields)), ("ref2va", 6))
        self.assertIn("glowing bunny", sections["detailed_description"])
        self.assertNotIn("[Shot 1] At 00:00.000", before)
        self.assertIn("Reference assignments", sections["subject_definitions"])
        self.assertNotIn("Action:", before)
        self.assertNotIn("Develop the described action", before)
        plan["shots"][0]["authored_prompt"] = script.replace("slowly dollies inward", "remains locked at eye level")
        edited = studio.compile_reviewed_shots(plan, str(self.audio_path))["shots"][0]["prompt"]
        self.assertIn("remains locked at eye level", edited)
        self.assertNotIn("slowly dollies inward", edited)

    def test_director_dialogue_guidance_stays_inside_soundscape(self):
        self.audio["performance_mode"] = "On-screen dialogue"
        self.audio["alignment"] = {"status": "verified", "sample_rate": 48000, "events": [{"start_sample": 12000, "end_sample": 60000, "text": "Hello bunny"}]}
        studio._atomic_json(self.audio_path, self.audio)
        script = "subject_definitions:\nGirl.\n\nsummary:\nGreeting.\n\nretention_analysis:\nIdentity.\n\ndetailed_description:\n[Shot 1] At 00:00.000 the girl greets her bunny.\n\noverall_soundscape:\nDialogue from <Audio 1>.\n\nnon_diegetic_music:\nNone."
        plan = self.plan(8, {"shots": [{"duration_seconds": 8, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]})
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(reviewed, studio.compile_reviewed_shots(reviewed, str(self.audio_path)))
        sections = studio._section_map(reviewed["shots"][0]["prompt"])[2]
        self.assertIn("Hello bunny", sections["overall_soundscape"])
        self.assertEqual(sections["non_diegetic_music"], "None.")

    def test_authored_cut_survives_generation_window_split(self):
        treatment = {"brief": "Performance", "shots": [{"id": "verse", "duration_seconds": 17, "camera": "orbit", "action": "dance"}, {"id": "chorus", "duration_seconds": 7, "boundary": "cut"}]}
        plan = self.plan(24, treatment)
        self.assertEqual([s["boundary"] for s in plan["shots"]], ["cut", "continue", "continue", "cut"])
        self.assertEqual(plan["actual_cut_frames"], [0, 17 * 24])
        self.assertIn("orbit", plan["shots"][0]["prompt"])
        self.assertIn("preceding shot", plan["shots"][1]["prompt"])
        self.assertIn("do not invent singing", plan["shots"][0]["prompt"])

    def test_native_director_actions_rebase_across_generation_windows(self):
        script = "subject_definitions:\nThe girl in <Picture 1>.\n\nsummary:\nShe opens a gate for her bunny.\n\nretention_analysis:\nPreserve identity.\n\ndetailed_description:\nCinematic anime. [Shot 1] At 00:00.000 the girl opens the gate, camera dollying inward. At 00:07.000 the bunny leaps through, camera following its arc.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        treatment = {"shots": [{"id": "gate", "duration_seconds": 12, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]}
        plan = studio.build_sequence(str(self.audio_path), json.dumps(treatment), self.refs, duration_seconds=12, max_shot_seconds=6)
        first, second = plan["shots"]
        self.assertEqual([(shot["start_frame"], shot["end_frame"], shot["boundary"]) for shot in plan["shots"]], [(0, 144, "cut"), (144, 288, "continue")])
        first_action = studio._section_map(first["authored_prompt"])[2]["detailed_description"]
        second_action = studio._section_map(second["authored_prompt"])[2]["detailed_description"]
        self.assertIn("[Shot 1] the girl opens the gate", first_action)
        self.assertNotIn("[Shot 1] At 00:00.000", first_action)
        self.assertNotIn("bunny leaps", first_action)
        self.assertIn("At 00:01.000 the bunny leaps", second_action)
        self.assertNotIn("At 00:07.000", second_action)
        self.assertNotIn("At 00:00.000 the girl opens", second_action)
        self.assertIn("girl opens the gate", second_action)
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(reviewed, studio.compile_reviewed_shots(reviewed, str(self.audio_path)))

    def test_shortened_director_shot_requires_action_timestamps_inside_new_duration(self):
        script = "subject_definitions:\nGirl.\n\nsummary:\nGreeting.\n\nretention_analysis:\nIdentity.\n\ndetailed_description:\n[Shot 1] The girl stands still. At 00:06.000 the girl greets her bunny.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        plan = self.plan(8, {"shots": [{"duration_seconds": 8, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]})
        plan["shots"][0]["end_frame"] = 5 * 24
        with self.assertRaisesRegex(ValueError, "outside.*5s"):
            studio.compile_reviewed_shots(plan, str(self.audio_path))
        plan["shots"][0]["authored_prompt"] = script.replace("At 00:06.000", "At 00:04.000")
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(reviewed["total_frames"], 120)
        self.assertIn("At 00:04.000 the girl greets", reviewed["shots"][0]["prompt"])

    def test_native_director_picture_roles_survive_reordering_and_repeated_review(self):
        bunny = self.root / "bunny.png"
        Image.new("RGB", (32, 64), "green").save(bunny)
        self.refs = json.dumps([{"path": str(self.ref), "role": "girl"}, {"path": str(bunny), "role": "bunny"}])
        script = "subject_definitions:\nThe girl is <Subject 1> from <Picture 1>; the bunny is <Subject 2> from <Picture 2>.\n\nsummary:\nThey greet each other.\n\nretention_analysis:\nPreserve both distinct subjects.\n\ndetailed_description:\n[Shot 1] At 00:00.000 the girl kneels beside the bunny; the camera remains at eye level.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        plan = self.plan(8, {"shots": [{"duration_seconds": 8, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]})
        plan["shots"][0]["references"].reverse()
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        authored = reviewed["shots"][0]["authored_prompt"]
        self.assertIn("girl is <Subject 1> from <Picture 2>", authored)
        self.assertIn("bunny is <Subject 2> from <Picture 1>", authored)
        self.assertEqual(reviewed, studio.compile_reviewed_shots(reviewed, str(self.audio_path)))
        reviewed["shots"][0]["references"] = reviewed["shots"][0]["references"][1:]
        with self.assertRaisesRegex(ValueError, "Restore that reference"):
            studio.compile_reviewed_shots(reviewed, str(self.audio_path))

    def test_same_picture_merges_physical_reference_and_preserves_distinct_subjects(self):
        bunny = self.root / "bunny.png"
        Image.new("RGB", (32, 64), "green").save(bunny)
        self.refs = json.dumps([{"path": str(self.ref), "role": "girl"}, {"path": str(bunny), "role": "bunny"}, {"path": str(self.ref), "role": "environment"}])
        script = "subject_definitions:\n<Subject 1> the girl comes from <Picture 1>; <Subject 2> the bunny comes from <Picture 2>; <Subject 3> the environment comes from <Picture 3>.\n\nsummary:\nThey explore the garden.\n\nretention_analysis:\nPreserve each assigned role.\n\ndetailed_description:\n[Shot 1] At 00:00.000 the girl walks beside the bunny through the garden; the camera slowly tracks them.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        plan = self.plan(8, {"shots": [{"duration_seconds": 8, "prompt": script, "prompt_format": "minimax_h3_ref2va"}]})
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertIn("girl comes from <Picture 1>", reviewed["shots"][0]["authored_prompt"])
        self.assertIn("<Subject 3> the environment comes from <Picture 1>", reviewed["shots"][0]["authored_prompt"])
        self.assertEqual(len(reviewed["shots"][0]["references"]), 2)
        self.assertEqual(reviewed["shots"][0]["references"][0]["role"], "girl; environment")
        self.assertEqual(reviewed["shots"][0]["references"][0]["roles"], ["girl", "environment"])
        reviewed["shots"][0]["references"].reverse()
        reordered = studio.compile_reviewed_shots(reviewed, str(self.audio_path))
        self.assertIn("girl comes from <Picture 2>", reordered["shots"][0]["authored_prompt"])
        self.assertIn("environment comes from <Picture 2>", reordered["shots"][0]["authored_prompt"])
        self.assertIn("bunny comes from <Picture 1>", reordered["shots"][0]["authored_prompt"])
        self.assertEqual(reordered, studio.compile_reviewed_shots(reordered, str(self.audio_path)))

    def test_reference_normalization_remaps_picture_tags_once_without_touching_subjects(self):
        refs = [{"path": "girl.png", "sha256": "girl", "role": "girl"}, {"path": "bunny.png", "sha256": "bunny", "role": "bunny"}, {"path": "same-girl.png", "sha256": "girl", "role": "forest"}]
        original = copy.deepcopy(refs)
        normalized, mapping = studio.normalize_references(refs)
        self.assertEqual(refs, original)
        self.assertEqual(mapping, {1: 1, 2: 2, 3: 1})
        self.assertEqual([ref["role"] for ref in normalized], ["girl; forest", "bunny"])
        self.assertEqual(studio.normalize_references(normalized), (normalized, {1: 1, 2: 2}))
        prompt = "<Subject 1> from <Picture 1>; <Subject 2> from <Picture 2>; <Subject 3> from <Picture 3>."
        merged = studio.remap_picture_tags(prompt, mapping)
        self.assertEqual(merged, prompt.replace("<Picture 3>", "<Picture 1>"))
        swapped = studio.remap_picture_tags(merged, {1: 2, 2: 1})
        self.assertEqual(swapped, "<Subject 1> from <Picture 2>; <Subject 2> from <Picture 1>; <Subject 3> from <Picture 2>.")

    def test_reference_role_metadata_preserves_punctuation_and_is_authoritative(self):
        value = [{"path": str(self.ref), "role": "stale display", "roles": ["girl; blue dress", "forest"]}, {"path": str(self.ref), "role": "forest"}]
        refs, _ = studio.normalize_references(studio._references(value, self.audio_path))
        self.assertEqual(refs[0]["roles"], ["girl; blue dress", "forest"])
        self.assertEqual(refs[0]["role"], "girl; blue dress; forest")
        self.assertEqual(studio._references(refs, self.audio_path), refs)
        for invalid in ([], "girl", [None]):
            with self.subTest(roles=invalid), self.assertRaisesRegex(ValueError, "role labels"):
                studio._references([{"path": str(self.ref), "roles": invalid}], self.audio_path)

    def test_tail_first_picture_bindings_survive_boundary_edits_and_repeated_review(self):
        script = "subject_definitions:\n<Subject 1> is the girl in <Picture 1>.\n\nsummary:\nThe girl advances through the gate.\n\nretention_analysis:\n<Picture 1> supplies identity.\n\ndetailed_description:\n[Shot 1] <Subject 1> walks through the open gate; the camera follows her.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        plan = self.plan(16, {"shots": [{"id": "a", "duration_seconds": 8, "prompt": script}, {"id": "b", "duration_seconds": 8, "prompt": script, "boundary": "continue"}]})
        continuation = plan["shots"][1]
        self.assertEqual(continuation["reference_layout"], "tail_first")
        self.assertEqual(continuation["director_reference_order"][0], {"continuity_tail": True})
        self.assertIn("girl in <Picture 2>", continuation["authored_prompt"])
        self.assertIn("<Picture 1>: [reference] exact retained final frame", continuation["prompt"])
        self.assertIn("Do not restart from a clean reference composition", continuation["prompt"])
        self.assertNotIn("<Picture 3>", continuation["prompt"])
        continuation["boundary"] = "cut"
        cut = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertIn("girl in <Picture 1>", cut["shots"][1]["authored_prompt"])
        self.assertNotIn("retained final frame", cut["shots"][1]["prompt"])
        cut["shots"][1]["boundary"] = "continue"
        restored = studio.compile_reviewed_shots(cut, str(self.audio_path))
        self.assertEqual(restored["shots"][1], continuation | {"boundary": "continue"})
        self.assertEqual(restored, studio.compile_reviewed_shots(restored, str(self.audio_path)))

    def test_legacy_duplicate_plan_requires_preview_and_does_not_mutate_approved_source(self):
        script = "subject_definitions:\n<Subject 1> is the girl in <Picture 1>; <Subject 2> is the forest from <Picture 2>.\n\nsummary:\nShe walks deeper into the forest.\n\nretention_analysis:\nPreserve both assigned roles.\n\ndetailed_description:\n[Shot 1] <Subject 1> walks forward through <Subject 2>; the camera follows her.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        refs = studio._references([{"path": str(self.ref), "role": "girl"}, {"path": str(self.ref), "role": "forest"}], self.audio_path)
        plan = self.plan(8)
        plan["approved"] = True
        plan["shots"][0].update(prompt=script, authored_prompt=script, prompt_format="minimax_h3_ref2va", references=refs, director_reference_order=studio._reference_order(refs))
        for key in ("reference_layout", "action", "camera", "audio_direction"):
            plan["shots"][0].pop(key, None)
        original = copy.deepcopy(plan)
        with self.assertRaisesRegex(ValueError, "Preview the shot plan"):
            studio._validate_sequence(plan, self.audio)
        self.assertEqual(plan, original)
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertFalse(reviewed["approved"])
        self.assertNotIn("identity", reviewed)
        self.assertEqual(len(reviewed["shots"][0]["references"]), 1)
        self.assertIn("<Subject 2> is the forest from <Picture 1>", reviewed["shots"][0]["authored_prompt"])
        self.assertEqual(plan, original)

    def test_changed_canonical_prompt_is_rejected_instead_of_recompiled_during_render(self):
        script = "subject_definitions:\nGirl.\n\nsummary:\nShe walks.\n\nretention_analysis:\nIdentity.\n\ndetailed_description:\n[Shot 1] The girl walks forward; the camera follows.\n\noverall_soundscape:\nFollow <Audio 1>.\n\nnon_diegetic_music:\nApproved song."
        plan = self.plan(8, {"shots": [{"duration_seconds": 8, "prompt": script}]})
        plan["approved"] = True
        plan["shots"][0]["authored_prompt"] = script.replace("walks forward", "turns left")
        original = copy.deepcopy(plan)
        with self.assertRaisesRegex(ValueError, "Preview the shot plan"):
            studio._validate_sequence(plan, self.audio)
        self.assertEqual(plan, original)

    def test_one_four_five_twelve_shot_clocks_and_descriptor_only_output(self):
        path, args = self._renderer_setup()
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        def sample(*args):
            return {"video": torch.zeros(1, 24, 2, 1, 1), "audio": torch.zeros(1, 32, 2, 2)}
        for count, seconds in ((1, 5), (4, 5), (5, 5), (12, 5), (12, 8)):
            with self.subTest(shots=count, duration=count * seconds):
                plan = self.plan(count * seconds, {"brief": "Performance", "shots": [{"id": f"shot_{index}", "duration_seconds": seconds} for index in range(count)]})
                self.assertEqual(len(plan["shots"]), count)
                self.assertEqual(plan["total_frames"], count * seconds * 24)
                self.assertEqual(plan["shots"][-1]["audio_end_sample"], 12000 + count * seconds * 48000)
                plan["approved"] = True
                studio._atomic_json(path, plan)
                with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
                    result = studio.H3SequenceRender().render(**args)
                self.assertTrue(all(isinstance(value, str) for value in result["result"]))
                takes = studio._read(result["result"][0])
                self.assertEqual(len(takes["shots"]), count)
                self.assertEqual(sum(shot["frame_count"] for shot in takes["shots"]), count * seconds * 24)

    def test_verified_dialogue_events_are_local_and_silent_gaps_remain_nonvocal(self):
        self.audio["performance_mode"] = "On-screen dialogue"
        self.audio["alignment"] = {"status": "verified", "sample_rate": 48000, "events": [{"start_sample": 12000 + 48000, "end_sample": 12000 + 96000, "text": "Hello world"}]}
        studio._atomic_json(self.audio_path, self.audio)
        plan = self.plan(16)
        self.assertIn('"start_seconds":1.0', plan["shots"][0]["prompt"])
        self.assertIn("Hello world", plan["shots"][0]["prompt"])
        self.assertIn("no audible aligned words", plan["shots"][1]["prompt"])
        self.audio["alignment"]["status"] = "unverified"
        studio._atomic_json(self.audio_path, self.audio)
        with self.assertRaisesRegex(ValueError, "verified audio alignment"):
            self.plan(16)

    def test_local_prompt_edit_keeps_unrelated_shot_seed_and_prompt(self):
        treatment = {"brief": "Performance", "shots": [{"id": "a", "duration_seconds": 8, "prompt": "Dance"}, {"id": "b", "duration_seconds": 8, "prompt": "Product"}]}
        before = self.plan(16, treatment)
        treatment["shots"][0]["prompt"] = "Run"
        after = self.plan(16, treatment)
        self.assertEqual(before["shots"][1], after["shots"][1])
        self.assertNotEqual(before["identity"], after["identity"])

    def test_local_prompt_inherits_complete_treatment_brief_unless_shot_overrides_it(self):
        brief = "Aster performs in the Mars glass dome, with warm sunset and cyan lighting."
        treatment = {"brief": brief, "shots": [{"id": "a", "duration_seconds": 8, "prompt": "[Shot 1] Move into a close-up."}, {"id": "b", "duration_seconds": 8, "brief": "Aster walks through a sunlit garden on Earth.", "prompt": "A wide reveal."}]}
        plan = self.plan(16, treatment)
        first, second = [shot["prompt"] for shot in plan["shots"]]
        self.assertIn(brief, first)
        self.assertIn("Move into a close-up.", first)
        self.assertEqual(first.count("[Shot 1]"), 1)
        self.assertIn("sunlit garden on Earth", second)
        self.assertNotIn("Mars glass dome", second)
        explicit = self.plan(8, {"brief": brief, "shots": [{"duration_seconds": 8, "prompt": brief + " A wide reveal."}]})
        self.assertEqual(explicit["shots"][0]["prompt"].count(brief), 1)

    def test_review_compiler_replaces_camera_once_in_known_old_prompt(self):
        plan = self.plan(8, {"brief": "Aster in the Mars dome.", "shots": [{"duration_seconds": 8, "camera": "Old orbit around the performer."}]})
        shot = plan["shots"][0]
        for key in ("authored_prompt", "action", "audio_direction", "dialogue"):
            shot.pop(key)
        shot["camera"] = "A locked eye-level close-up."
        result = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        resolved = result["shots"][0]
        self.assertEqual(resolved["prompt"].count("\nCamera:"), 1)
        self.assertIn("Camera: A locked eye-level close-up.", resolved["prompt"])
        self.assertNotIn("Old orbit", resolved["prompt"])
        self.assertIn("Aster in the Mars dome.", resolved["authored_prompt"])
        self.assertNotIn("\nCamera:", resolved["authored_prompt"])
        self.assertFalse(result["approved"])
        self.assertNotIn("identity", result)

    def test_review_compiler_refreshes_boundary_reference_order_and_duration(self):
        plan = self.plan(16)
        shot = plan["shots"][1]
        shot["references"] = [{"path": str(self.ref), "role": "glass product"}, {"path": str(self.ref), "role": "lead performer"}]
        shot["boundary"] = "continue"
        shot["end_frame"] = 372
        result = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        resolved = result["shots"][1]
        self.assertIn("<Picture 2>: glass product; lead performer", resolved["prompt"])
        self.assertEqual(len(resolved["references"]), 1)
        self.assertIn("Boundary: <Picture 1> is the preceding shot", resolved["prompt"])
        self.assertNotIn("Begin a deliberate", resolved["prompt"])
        self.assertIn("This generation covers 7.500000 seconds", resolved["prompt"])
        for marker in ("References:", "Boundary:", "This generation covers "):
            self.assertEqual(resolved["prompt"].count(marker), 1)
        self.assertEqual(resolved["audio_end_sample"], 12000 + 372 * 2000)
        self.assertEqual(resolved["native_frame_count"], studio.align_frame_count(180))
        self.assertEqual(result["actual_cut_frames"], [0])
        shot["references"] = []
        with self.assertRaisesRegex(ValueError, "one to eight"):
            studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))

    def test_review_compiler_preserves_unedited_prompt_and_is_idempotent(self):
        plan = self.plan(16)
        before = copy.deepcopy(plan)
        for shot in plan["shots"]:
            for key in ("authored_prompt", "action", "camera", "audio_direction", "dialogue"):
                shot.pop(key)
        legacy = copy.deepcopy(plan)
        first = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        second = studio.VideoStudioSequencePlan.compile_reviewed_shots(first, str(self.audio_path))
        self.assertEqual(plan, legacy)
        self.assertEqual([shot["prompt"] for shot in first["shots"]], [shot["prompt"] for shot in before["shots"]])
        self.assertEqual(first, second)
        self.assertEqual(first["shots"][0]["prompt"].count("do not invent singing"), 1)

    def test_review_compiler_keeps_authored_fields_separate_from_resolved_prompt(self):
        plan = self.plan(8)
        shot = plan["shots"][0]
        shot.update(authored_prompt="The same performer raises a glass bottle in the Mars dome.", action="Raise the bottle once.", camera="Locked medium shot.", audio_direction="Follow the quiet instrumental passage.")
        result = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertIn("Action: Raise the bottle once.", result["shots"][0]["prompt"])
        self.assertNotIn("A dancer performs in a studio", result["shots"][0]["prompt"])
        shot["authored_prompt"] = shot["prompt"]
        with self.assertRaisesRegex(ValueError, "contains compiled sections"):
            studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))

    def test_review_compiler_keeps_explicit_audio_instruction_in_natural_mode(self):
        self.audio["performance_mode"] = "Natural"
        studio._atomic_json(self.audio_path, self.audio)
        direction = "Follow the music. Concentrate on whole-body choreography; do not invent singing or lip-sync."
        plan = self.plan(8, {"brief": "Performance", "shots": [{"duration_seconds": 8, "audio_direction": direction}]})
        result = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(result["shots"][0]["audio_direction"], direction)
        self.assertEqual(result["shots"][0]["prompt"], plan["shots"][0]["prompt"])

    def test_review_compiler_requires_actual_dialogue_in_the_edited_window(self):
        self.audio.update(performance_mode="On-screen dialogue", alignment={"status": "verified", "sample_rate": 48000, "events": [{"start_sample": 12000 + 48000, "end_sample": 12000 + 96000, "text": "Hello world"}]})
        studio._atomic_json(self.audio_path, self.audio)
        plan = self.plan(8)
        plan["shots"][0]["dialogue"] = "Hello world"
        result = studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertEqual(result["shots"][0]["prompt"].count("Verified audible events, local seconds:"), 1)
        self.assertIn('"start_seconds":1.0', result["shots"][0]["prompt"])
        plan["shots"][0]["dialogue"] = "Invented words"
        with self.assertRaisesRegex(ValueError, "does not match"):
            studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        plan["shots"][0].update(dialogue="Hello world", end_frame=12)
        with self.assertRaisesRegex(ValueError, "does not match"):
            studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))
        self.audio["alignment"]["status"] = "unverified"
        studio._atomic_json(self.audio_path, self.audio)
        with self.assertRaisesRegex(ValueError, "verified audio alignment"):
            studio.VideoStudioSequencePlan.compile_reviewed_shots(plan, str(self.audio_path))

    def test_non_contiguous_treatment_and_changed_reference_fail(self):
        with self.assertRaisesRegex(ValueError, "continuous"):
            self.plan(8, {"brief": "Test", "shots": [{"start_frame": 2, "end_frame": 194}]})
        plan = self.plan(8)
        plan["approved"] = True
        self.ref.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "reference image changed"):
            studio._validate_sequence(plan, self.audio)

    def test_approval_roundtrip_and_no_output_nodes(self):
        node = studio.VideoStudioSequencePlan()
        args = dict(audio_descriptor_path=str(self.audio_path), treatment_json='{"brief":"Performance"}', references_json=self.refs, output_directory=str(self.root), root_seed=42, aspect_ratio="9:16", duration_seconds=8, max_shot_seconds=8)
        output = node.plan(**args)
        path = output["result"][0]
        self.assertEqual(output["ui"]["video_studio"], [{"sequence_descriptor_path": path}])
        plan = studio._read(path)
        self.assertEqual((plan["width"], plan["height"]), (1088, 1920))
        plan["approved"] = True
        studio._atomic_json(path, plan)
        node.plan(**args)
        self.assertTrue(studio._read(path)["approved"])
        self.assertFalse(getattr(node, "OUTPUT_NODE", False))
        self.assertFalse(getattr(studio.H3SequenceRender, "OUTPUT_NODE", False))

    def test_ffv1_16bit_clean_plate_and_exact_float_tail(self):
        latent = self.root / "latent.safetensors"
        save_file({"video": torch.ones(1, 24, 2, 1, 1, dtype=torch.float16)}, str(latent))
        frames = torch.linspace(0, 1, 5 * 16 * 16 * 3).reshape(5, 16, 16, 3)
        def decode(samples, max_frames):
            yield frames[:3]
            yield frames[3:]
        decoder = types.SimpleNamespace(iter_decode_frames=decode)
        plate, tail = self.root / "clean.mkv", self.root / "tail.safetensors"
        progress = []
        probe = studio._clean_plate(latent, decoder, plate, tail, 4, 16, 16, progress=lambda current, total: progress.append((current, total)))
        self.assertEqual(progress, [(3, 4), (4, 4)])
        self.assertEqual(probe["validation"], "stream properties and completed writer frame count")
        cache_path = self.root / "plate.json"
        studio._atomic_json(cache_path, {"identity": "plate", "path": str(plate), "path_sha256": studio._file_hash(plate), "tail_path": str(tail), "tail_path_sha256": studio._file_hash(tail)})
        cached = studio._valid_clean_plate(cache_path, "plate", 4, 16, 16)
        self.assertEqual(cached["media_probe"]["validation"], "complete frame decode")
        self.assertEqual(cached["media_probe"]["frame_count"], 4)
        self.assertIsNone(studio._valid_clean_plate(cache_path, "plate", 5, 16, 16))
        self.assertIsNone(studio._valid_clean_plate(cache_path, "plate", 4, 32, 16))
        self.assertTrue(torch.equal(load_file(str(tail))["image"], frames[3:4]))
        with av.open(str(plate)) as container:
            self.assertEqual(container.streams.video[0].codec_context.name, "ffv1")
            decoded = list(container.decode(video=0))
        self.assertEqual(len(decoded), 4)
        self.assertEqual(decoded[0].format.name, "gbrp16le")
        result = np.stack([f.to_ndarray(format="rgb48le") for f in decoded])
        expected = frames[:4].mul(65535).round().to(torch.uint16).numpy()
        self.assertTrue(np.array_equal(result, expected))

    def test_processing_progress_throttles_frames_and_clears_percentage_for_next_phase(self):
        progress = studio._ProcessingProgress(self.root, self.audio_path)
        with mock.patch.object(studio.time, "monotonic", side_effect=[10.0, 10.1, 10.2, 10.3]):
            progress.update("decoding", "Decoding video frames", 0, 120)
            progress.update("decoding", "Decoding video frames", 8, 120)
            self.assertEqual(studio._read(progress.path)["current"], 0)
            progress.update("decoding", "Decoding video frames", 120, 120)
            self.assertEqual(studio._read(progress.path)["percent"], 100)
            progress.update("saving", "Saving finished shot")
        saved = studio._read(progress.path)
        self.assertEqual(saved["phase"], "saving")
        self.assertIsNone(saved["percent"])
        self.assertEqual(saved["source_path"], str(self.audio_path.resolve()))
        self.assertGreaterEqual(saved["updated_at"], saved["started_at"])

    def test_processing_progress_survives_windows_reader_locks_and_catches_up(self):
        for winerror in (5, 32, 33):
            with self.subTest(winerror=winerror):
                progress = studio._ProcessingProgress(self.root, self.audio_path)
                error = PermissionError("Progress reader holds the file")
                error.winerror = winerror
                with mock.patch.object(studio.time, "monotonic", side_effect=[10.0, 10.3, 10.4, 10.6]):
                    progress.update("decoding", "Decoding video frames", 0, 120)
                    with mock.patch.object(studio.os, "replace", side_effect=error) as replace:
                        progress.update("decoding", "Decoding video frames", 8, 120)
                        progress.update("decoding", "Decoding video frames", 16, 120)
                    self.assertEqual(replace.call_count, 1)
                    self.assertEqual(studio._read(progress.path)["current"], 0)
                    self.assertEqual(list(self.root.glob(".progress.json.*.partial")), [])
                    progress.update("decoding", "Decoding video frames", 24, 120)
                self.assertEqual(studio._read(progress.path)["current"], 24)

    def test_progress_does_not_hide_other_io_errors_or_artifact_save_failures(self):
        progress = studio._ProcessingProgress(self.root, self.audio_path)
        for error in (PermissionError("Directory permission denied"), OSError("Disk full")):
            with self.subTest(error=error), mock.patch.object(studio.os, "replace", side_effect=error):
                with self.assertRaises(type(error)):
                    progress.update("complete", "Replacement saved", 120, 120)
        error = PermissionError("Artifact file is locked")
        error.winerror = 5
        with mock.patch.object(studio.os, "replace", side_effect=error), self.assertRaises(PermissionError):
            studio._atomic_json(self.root / "generation.json", {"identity": "saved-generation"})
        self.assertEqual(list(self.root.glob(".*.partial")), [])

    @unittest.skipUnless(sys.platform == "win32", "Windows file sharing semantics")
    def test_processing_progress_continues_with_an_open_windows_file_reader(self):
        progress = studio._ProcessingProgress(self.root, self.audio_path)
        progress.update("decoding", "Decoding video frames", 0, 120)
        with progress.path.open("rb") as reader:
            with self.assertRaises(PermissionError):
                studio._atomic_json(progress.path, {"should_not_replace": True})
            progress.update("decoding", "Decoding video frames", 120, 120)
            self.assertEqual(json.loads(reader.read())["current"], 0)
        progress.update("complete", "Replacement saved", 120, 120)
        self.assertEqual(studio._read(progress.path)["phase"], "complete")
        self.assertEqual(list(self.root.glob(".progress.json.*.partial")), [])

    def test_audio_slice_seeks_to_exact_stereo_sample_range(self):
        source = np.arange(24000, dtype=np.int16).reshape(12000, 2)
        wav = self.root / "guide.wav"
        with wave.open(str(wav), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(source.tobytes())
        actual = studio._read_audio_slice(wav, 3817, 9973, 48000)["waveform"][0]
        expected = torch.from_numpy(source[3817:9973].astype(np.float32).T.copy() / 32768)
        self.assertTrue(torch.equal(actual, expected))

    def _renderer_setup(self):
        probe = mock.patch.object(studio, "_probe_clean_plate", side_effect=lambda path, keep, width, height, decode_frames=True: {"frame_count": keep, "width": width, "height": height, "fps": [24, 1], "validation": "fixture"})
        probe.start()
        self.addCleanup(probe.stop)
        plan = self.plan(24, {"brief": "Performance", "shots": [{"id": "a", "duration_seconds": 8}, {"id": "b", "duration_seconds": 8, "boundary": "continue"}, {"id": "c", "duration_seconds": 8, "boundary": "cut"}]})
        plan["approved"] = True
        path = self.root / "sequence.json"
        studio._atomic_json(path, plan)
        engine = self.root / "decoder.engine"
        engine.write_bytes(b"test-engine")
        decoder = types.SimpleNamespace(iter_decode_frames=lambda *a, **k: None, first_stage_model=types.SimpleNamespace(decoder_runner=types.SimpleNamespace(model_path=str(engine))))
        files = []
        names = {"diffusion_model": "minimax_h3_ref2va_test.safetensors", "lora": studio.REF2VA_LORA, "text_encoder": "text.safetensors", "reference_vae": "ref_vae.safetensors", "audio_vae": "audio_vae.safetensors"}
        for role, name in names.items():
            artifact = self.root / name
            artifact.write_bytes(role.encode())
            files.append({"role": role, "path": str(artifact), "sha256": studio._file_hash(artifact)})
        fingerprint = json.dumps({"schema": "video_studio.model_recipe.v1", "files": files, "lora_strength": 0.75, "attention": "SageAttention auto"})
        args = dict(sequence_manifest_path=str(path), model=types.SimpleNamespace(model_options={}), clip=None, reference_vae=None, audio_vae=None, decoder_vae=decoder, recipe="Baseline 7-step", model_fingerprint=fingerprint, output_directory=str(self.root / "render"))
        return path, args

    def test_official_four_step_uses_euler_and_full_lora_strength(self):
        _, args = self._renderer_setup()
        candidate = studio.RECIPES["Turbo 4-step (unqualified)"]
        self.assertEqual((candidate["sampler"], candidate["steps"], candidate["lora_strength"]), ("euler", 4, 1.0))
        with self.assertRaisesRegex(ValueError, "strength 1"):
            studio._model_provenance(args["model_fingerprint"], candidate)

    def test_recipe_loader_owns_strength_native_loaders_and_provenance(self):
        _, args = self._renderer_setup()
        fingerprint = json.loads(args["model_fingerprint"])
        files = {entry["role"]: Path(entry["path"]) for entry in fingerprint["files"]}
        engine = self.root / "decoder.engine"
        by_name = {path.name: str(path) for path in [*files.values(), engine]}
        lora_loader = types.SimpleNamespace(load_lora_model_only=mock.Mock(return_value=("lora-model",)))
        sage = types.SimpleNamespace(patch=mock.Mock(return_value=("sage-model",)))
        trt = types.SimpleNamespace(load_vae=mock.Mock(return_value=("trt-decoder",)))
        with mock.patch.object(studio.folder_paths, "get_full_path_or_raise", side_effect=lambda folder, name: by_name[name]), mock.patch.object(studio.core_nodes, "UNETLoader", return_value=types.SimpleNamespace(load_unet=lambda *a: ("model",))), mock.patch.object(studio.core_nodes, "LoraLoaderModelOnly", return_value=lora_loader), mock.patch.object(studio.core_nodes, "CLIPLoader", return_value=types.SimpleNamespace(load_clip=lambda *a: ("clip",))), mock.patch.object(studio.core_nodes, "VAELoader", return_value=types.SimpleNamespace(load_vae=lambda name: (name,))), mock.patch.dict(studio.core_nodes.NODE_CLASS_MAPPINGS, {"PathchSageAttentionKJ": lambda: sage, "MiniMaxH3TRTVAEOptimizedLoader": lambda: trt}):
            output = studio.VideoStudioH3Models().load("Turbo 4-step (unqualified)", files["diffusion_model"].name, files["lora"].name, files["text_encoder"].name, files["reference_vae"].name, files["audio_vae"].name, engine.name)
        self.assertEqual(output[0], "sage-model")
        self.assertEqual(lora_loader.load_lora_model_only.call_args.args[-1], 1.0)
        self.assertEqual(sage.patch.call_args.args[1:], ("auto", False))
        self.assertEqual(trt.load_vae.call_args.args, (engine.name, "None", 4))
        self.assertEqual(json.loads(output[5])["files"], fingerprint["files"])
        self.assertEqual(output[6], "Turbo 4-step (unqualified)")

    def test_model_hash_cache_invalidates_when_file_changes(self):
        path = self.root / "model.bin"
        path.write_bytes(b"first")
        before = studio._model_file_hash(path)
        path.write_bytes(b"second-longer")
        self.assertNotEqual(before, studio._model_file_hash(path))

    def test_additional_lora_loads_after_required_lora_and_changes_fingerprint(self):
        _, args = self._renderer_setup()
        files = {entry["role"]: Path(entry["path"]) for entry in json.loads(args["model_fingerprint"])["files"]}
        extra = self.root / "look.safetensors"
        extra.write_bytes(b"additional H3 weights")
        name = "my-styles/look.safetensors"
        engine = self.root / "decoder.engine"
        by_name = {path.name: str(path) for path in [*files.values(), engine]}
        by_name[name] = str(extra)
        baseline = types.SimpleNamespace(patches={"weight": [(0.75,)]})
        added = types.SimpleNamespace(patches={"weight": [(0.75,), (0.6,)]})
        loader = types.SimpleNamespace(load_lora_model_only=mock.Mock(side_effect=[(baseline,), (added,)]))
        inputs = dict(recipe="Baseline 7-step", diffusion_model=files["diffusion_model"].name, lora=files["lora"].name,
                      text_encoder=files["text_encoder"].name, reference_vae=files["reference_vae"].name,
                      audio_vae=files["audio_vae"].name, decoder_engine=engine.name, additional_lora=name, additional_lora_strength=0.6)
        with mock.patch.object(studio.folder_paths, "get_filename_list", return_value=[name]), \
             mock.patch.object(studio.folder_paths, "get_full_path_or_raise", side_effect=lambda folder, name: by_name[name]), \
             mock.patch.object(studio.core_nodes, "UNETLoader", return_value=types.SimpleNamespace(load_unet=lambda *a: ("model",))), \
             mock.patch.object(studio.core_nodes, "LoraLoaderModelOnly", return_value=loader), \
             mock.patch.object(studio.core_nodes, "CLIPLoader", return_value=types.SimpleNamespace(load_clip=lambda *a: ("clip",))), \
             mock.patch.object(studio.core_nodes, "VAELoader", return_value=types.SimpleNamespace(load_vae=lambda name: (name,))), \
             mock.patch.dict(studio.core_nodes.NODE_CLASS_MAPPINGS, {"PathchSageAttentionKJ": lambda: types.SimpleNamespace(patch=lambda model, *a: (model,)), "MiniMaxH3TRTVAEOptimizedLoader": lambda: types.SimpleNamespace(load_vae=lambda *a: ("decoder",))}):
            output = studio.VideoStudioH3Models().load(**inputs)
            before = studio.VideoStudioH3Models.IS_CHANGED(**inputs)
            after = studio.VideoStudioH3Models.IS_CHANGED(**{**inputs, "additional_lora_strength": 0.8})
            loader.load_lora_model_only.side_effect = [(baseline,), (baseline,)]
            with self.assertRaisesRegex(ValueError, "does not match the H3 model"):
                studio.VideoStudioH3Models().load(**inputs)
        self.assertIs(output[0], added)
        self.assertEqual(loader.load_lora_model_only.call_args_list[:2], [mock.call("model", files["lora"].name, 0.75), mock.call(baseline, name, 0.6)])
        provenance = json.loads(output[5])
        self.assertEqual(provenance["additional_lora_strength"], 0.6)
        self.assertEqual(provenance["files"][-1]["sha256"], studio._file_hash(extra))
        self.assertNotEqual(before, after)
        studio._model_provenance(output[5], studio.RECIPES["Baseline 7-step"])
        extra.write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "Model artifact changed: additional_lora"):
            studio._model_provenance(output[5], studio.RECIPES["Baseline 7-step"])

    def test_additional_lora_rejects_unknown_files_and_invalid_strength(self):
        with mock.patch.object(studio.folder_paths, "get_filename_list", return_value=["styles/look.safetensors"]), \
             mock.patch.object(studio.folder_paths, "get_full_path_or_raise") as resolver:
            for name in ("../look.safetensors", "C:/look.safetensors", "missing.safetensors"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unavailable"):
                    studio.VideoStudioH3Models._files("model", "lora", "text", "ref", "audio", name)
            resolver.assert_not_called()
        for value in (True, "1", float("nan"), float("inf"), -2.1, 2.1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "LoRA strength"):
                studio._validate_lora_strength(value)

    def test_custom_generation_workflow_passes_comfy_prompt_validation(self):
        (self.root / "decoder.engine").write_bytes(b"engine")
        prompt = {
            "4": {"class_type": "VideoStudioH3Models", "inputs": {
                "recipe": "Baseline 7-step", "diffusion_model": "model", "lora": "required",
                "text_encoder": "text", "reference_vae": "reference", "audio_vae": "audio",
                "decoder_engine": "decoder.engine", "additional_lora": "styles/look", "additional_lora_strength": 0.8}},
            "5": {"class_type": "H3SequenceRender", "inputs": {
                "sequence_manifest_path": "sequence.json", "output_directory": "output/test",
                "model": ["4", 0], "clip": ["4", 1], "reference_vae": ["4", 2], "audio_vae": ["4", 3],
                "decoder_vae": ["4", 4], "model_fingerprint": ["4", 5], "recipe": ["4", 6],
                "selected_shot_ids": "[]", "sampling_steps": 12}},
        }
        with mock.patch.dict(studio.core_nodes.NODE_CLASS_MAPPINGS, studio.NODE_CLASS_MAPPINGS), \
             mock.patch.object(studio.H3SequenceRender, "OUTPUT_NODE", True, create=True), \
             mock.patch.object(studio.folder_paths, "get_filename_list", return_value=["model", "required", "text", "reference", "audio", "styles/look"]), \
             mock.patch.object(studio.folder_paths, "get_folder_paths", return_value=[str(self.root)]):
            valid, error, outputs, node_errors = asyncio.run(execution.validate_prompt("custom-settings", prompt, None))
        self.assertTrue(valid, (error, node_errors))
        self.assertEqual(outputs, ["5"])

    def test_sampling_fingerprint_ignores_planner_and_decode_changes(self):
        source = Path(studio.__file__).read_text()
        path = self.root / "sampling_source.py"
        path.write_text(source.replace('"A coherent cinematic music video."', '"A different planning default."').replace('"Clean plate contains extra frames."', '"Extra cached frames."'))
        before = studio._sampling_implementation()
        self.assertEqual(before, studio._sampling_implementation(path))
        path.write_text(source.replace('images["ref_image_0"] = _resize_reference(tail, width * height)', 'images["ref_image_0"] = _resize_reference(tail, width * height / 2)'))
        self.assertNotEqual(before, studio._sampling_implementation(path))

    def test_loader_discovers_trt_engines_outside_standard_vae_extensions(self):
        engine = self.root / "engines" / "decoder.engine"
        engine.parent.mkdir()
        engine.write_bytes(b"engine")
        with mock.patch.object(studio.folder_paths, "get_folder_paths", return_value=[str(self.root)]), mock.patch.object(studio.folder_paths, "get_filename_list", return_value=[]):
            options = studio.VideoStudioH3Models.INPUT_TYPES()["required"]["decoder_engine"][0]
        self.assertEqual(options, [str(Path("engines") / "decoder.engine")])

    def test_native_conditioning_accepts_private_worker_reference_layout(self):
        clip = mock.Mock()
        clip.encode_from_tokens_scheduled.return_value = [[torch.zeros(1, 1, 1), {}]]
        vae = mock.Mock()
        vae.encode.return_value = torch.zeros(1, 24, 1, 2, 2)
        audio_vae = mock.Mock(audio_sample_rate=48000)
        audio_vae.encode.return_value = torch.zeros(1, 32, 2, 4)
        guide = {"waveform": torch.zeros(1, 2, 4800), "sample_rate": 48000}
        output = studio.MiniMaxH3ReferenceToVideo.execute(clip, vae, audio_vae, "[Shot 1] <Picture 1> follows <Audio 1>.", 32, 32, 5, "match", ref_images={"ref_image_0": torch.zeros(1, 32, 32, 3)}, ref_audios={"ref_audio_0": guide})
        positive, latent = output.result
        self.assertEqual([item["kind"] for item in positive[0][1]["minimax_refs"]], ["image", "audio"])
        video, audio = latent["samples"].unbind()
        self.assertEqual(tuple(video.shape), (1, 24, 2, 2, 2))
        self.assertEqual(audio.shape[1:3], (32, 2))
        self.assertEqual(vae.encode.call_args.args[0].shape, (1, 32, 32, 3))

    def test_native_conditioning_receives_tail_before_unique_clean_sources(self):
        bunny = self.root / "bunny.png"
        Image.new("RGB", (32, 64), "blue").save(bunny)
        refs, _ = studio.normalize_references(studio._references([{"path": str(self.ref), "role": "girl"}, {"path": str(bunny), "role": "bunny"}, {"path": str(self.ref), "role": "forest"}], self.audio_path))
        tail_path = self.root / "tail.safetensors"
        save_file({"image": torch.full((1, 32, 32, 3), 0.5)}, str(tail_path))
        images = studio._load_references(refs, 64, 64, tail_path)
        clip = mock.Mock()
        clip.encode_from_tokens_scheduled.return_value = [[torch.zeros(1, 1, 1), {}]]
        vae = mock.Mock()
        vae.encode.return_value = torch.zeros(1, 24, 1, 2, 2)
        prompt = "[Shot 1] Continue from <Picture 1>; use <Picture 2> for girl and forest identity and <Picture 3> for bunny identity."
        positive, latent = studio.MiniMaxH3ReferenceToVideo.execute(clip, vae, None, prompt, 64, 64, 5, "match", ref_images=images).result
        np.testing.assert_allclose([call.args[0][0, 0, 0].tolist() for call in vae.encode.call_args_list], [[0.5, 0.5, 0.5], [1., 0., 0.], [0., 0., 1.]], atol=1 / 255)
        self.assertEqual([item["kind"] for item in positive[0][1]["minimax_refs"]], ["image", "image", "image"])
        self.assertNotIn("minimax_keyframes", positive[0][1])
        video, _audio = latent["samples"].unbind()
        self.assertEqual(torch.count_nonzero(video).item(), 0)

    def test_renderer_recomputes_native_grid_after_review_edits(self):
        plan = self.plan(8)
        plan["approved"] = True
        plan["shots"][0]["native_frame_count"] = 999
        studio._validate_sequence(plan, self.audio)
        self.assertEqual(plan["shots"][0]["native_frame_count"], studio.align_frame_count(8 * 24))

    def test_continuation_tail_keeps_native_two_megapixel_detail(self):
        tail = torch.rand(1, 1088, 1920, 3, generator=torch.Generator().manual_seed(61))
        path = self.root / "tail.safetensors"
        save_file({"image": tail}, str(path))
        references = studio._references(self.refs, self.audio_path)
        loaded = studio._load_references(references, 1920, 1088, str(path))
        self.assertEqual(tuple(loaded["ref_image_0"].shape), (1, 1088, 1920, 3))
        self.assertTrue(torch.equal(loaded["ref_image_0"], tail))
        self.assertEqual(list(loaded), ["ref_image_0", "ref_image_1"])
        self.assertTrue(torch.equal(loaded["ref_image_1"][0, 0, 0], torch.tensor([1., 0., 0.])))

    def test_reference_roles_and_edited_boundaries_refresh_native_prompt(self):
        refs = json.dumps([{"path": str(self.ref), "role": "first dancer"}, {"path": str(self.ref), "role": "second dancer"}, {"path": str(self.ref), "role": "red product bottle"}])
        plan = studio.build_sequence(str(self.audio_path), json.dumps({"brief": "Two dancers present the bottle.", "shots": [{"id": "a", "duration_seconds": 8}, {"id": "b", "duration_seconds": 8, "boundary": "continue"}]}), refs, duration_seconds=16)
        self.assertIn("<Picture 1>: first dancer; second dancer; red product bottle", plan["shots"][0]["prompt"])
        self.assertIn("Keep distinct people, products, props and locations separate", plan["shots"][0]["prompt"])
        self.assertIn("<Picture 1> is the preceding", plan["shots"][1]["prompt"])
        plan["approved"] = True
        plan["shots"][1]["boundary"] = "cut"
        plan["shots"][1]["prompt"] = plan["shots"][1]["prompt"].replace("8.000000 seconds", "5.000000 seconds")
        unchanged = copy.deepcopy(plan)
        with self.assertRaisesRegex(ValueError, "Preview the shot plan"):
            studio._validate_sequence(plan, self.audio)
        self.assertEqual(plan, unchanged)
        reviewed = studio.compile_reviewed_shots(plan, str(self.audio_path))
        self.assertNotIn("<Picture 2>", reviewed["shots"][1]["prompt"])
        self.assertIn("Begin a deliberate new editorial shot", reviewed["shots"][1]["prompt"])
        self.assertIn("8.000000 seconds", reviewed["shots"][1]["prompt"])

    def test_measured_transition_cuts_use_window_sample_origin_and_require_review(self):
        window_path = self.root / "window.json"
        studio._atomic_json(window_path, {"suggested_excerpt": {"selected_excerpt_timeline": {"entries": [
            {"relative_start_seconds": 0, "rms_dbfs": -12, "onset_density_per_second": 2, "tonal_change_proxy": 0},
            {"relative_start_seconds": 6.5, "rms_dbfs": -20, "onset_density_per_second": 1, "tonal_change_proxy": 0.3},
        ]}}})
        self.audio["analysis"] = {"schema": "video_studio.audio_analysis.v1", "waveform_sha256": self.audio["waveform_sha256"], "windows": [{"start_sample": self.audio["excerpt_start_sample"], "end_sample": self.audio["excerpt_start_sample"] + 20 * 48000, "report_path": str(window_path), "time_origin": "master_samples"}]}
        studio._atomic_json(self.audio_path, self.audio)
        plan = self.plan(16)
        self.assertEqual(plan["shots"][0]["end_frame"], 156)
        self.assertEqual(plan["cut_observations"][0]["sample"], self.audio["excerpt_start_sample"] + 312000)
        self.assertFalse(plan["approved"])
        with self.assertRaisesRegex(ValueError, "Approve the shot plan"):
            studio._validate_sequence(plan, self.audio)
        authored = self.plan(16, {"brief": "Dance.", "cut_times_seconds": [7.5]})
        self.assertEqual(authored["shots"][0]["end_frame"], 180)

    def test_worker_reuses_native_node_contracts_and_preserves_latent_dtype(self):
        plan = self.plan(8)
        video = torch.full((1, 24, 2, 1, 1), 0.125, dtype=torch.bfloat16)
        audio_latent = torch.zeros(1, 32, 2, 2, dtype=torch.bfloat16)
        nested = types.SimpleNamespace(unbind=lambda: (video, audio_latent))
        result = lambda *values: types.SimpleNamespace(result=values)
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_read_audio_slice", return_value=guide), mock.patch.object(studio.MiniMaxH3ReferenceToVideo, "execute", return_value=result("conditioning", {"samples": "empty"})) as conditioning, mock.patch.object(studio.MiniMaxH3SigmaShift, "execute", return_value=result("shifted")), mock.patch.object(studio.BasicGuider, "execute", return_value=result("guider")), mock.patch.object(studio.RandomNoise, "execute", return_value=result("noise")), mock.patch.object(studio.KSamplerSelect, "execute", return_value=result("sampler")), mock.patch.object(studio.BasicScheduler, "execute", return_value=result("sigmas")), mock.patch.object(studio.SamplerCustomAdvanced, "execute", return_value=result({"samples": nested}, {})) as sampler:
            sampled = studio._sample_shot(plan["shots"][0], plan, self.audio, "model", "clip", "native-vae", "audio-vae", studio.RECIPES["Baseline 7-step"], None)
        self.assertEqual(conditioning.call_args.args[1], "native-vae")
        self.assertEqual(conditioning.call_args.args[-1], "match")
        self.assertEqual(sampler.call_args.args[:4], ("noise", "guider", "sampler", "sigmas"))
        self.assertTrue(torch.equal(sampled["video"], video))
        self.assertEqual(sampled["video"].dtype, torch.bfloat16)

    def test_musical_cut_proposals_preserve_observed_clocks_confidence_and_meter(self):
        report_path = self.root / "rhythm.json"
        music = {"schema": "video_studio.music_observations.v1", "sample_rate": 48000, "time_origin": "window_samples", "tempo_source": "auto", "manual_grid_used": False, "beats_per_bar": 3, "meter_basis": "supplied; not detected", "events": [
            {"kind": "beat", "sample": 6 * 48000, "confidence": .9, "strength": 1, "basis": "librosa_beat_track"},
            {"kind": "downbeat", "sample": 7 * 48000, "confidence": .8, "strength": .8, "basis": "accent_phase_estimate"},
            {"kind": "downbeat", "sample": 5 * 48000, "confidence": .4, "strength": 1, "basis": "accent_phase_estimate"},
            {"kind": "beat", "sample": 4 * 48000, "confidence": 1, "strength": 1, "basis": "extrapolated_grid"},
        ]}
        studio._atomic_json(report_path, {"video_studio_music_observations": music})
        self.audio["analysis"] = {"schema": "video_studio.audio_analysis.v1", "waveform_sha256": self.audio["waveform_sha256"], "windows": [{"start_sample": self.audio["excerpt_start_sample"], "report_path": str(report_path)}]}
        studio._atomic_json(self.audio_path, self.audio)
        plan = self.plan(16)
        self.assertEqual(plan["shots"][0]["end_frame"], 7 * 24)
        self.assertEqual([item["frame"] for item in plan["cut_observations"]], [6 * 24, 7 * 24])
        self.assertEqual(plan["cut_observations"][1]["sample"], self.audio["excerpt_start_sample"] + 7 * 48000)
        self.assertEqual(plan["cut_observations"][1]["beats_per_bar"], 3)
        self.assertIn("estimated", plan["cut_observations"][1]["reasons"][0])
        self.assertFalse(plan["approved"])
        music["manual_grid_used"] = True
        studio._atomic_json(report_path, {"video_studio_music_observations": music})
        self.assertEqual(self.plan(16)["cut_observations"], [])

    def test_verified_vocal_end_before_gap_can_propose_cut_without_beat_analysis(self):
        start = self.audio["excerpt_start_sample"]
        self.audio["alignment"] = {"status": "verified", "sample_rate": 48000, "events": [{"start_sample": start + 48000, "end_sample": start + 6 * 48000, "text": "A complete phrase."}, {"start_sample": start + 7 * 48000, "end_sample": start + 10 * 48000, "text": "Next phrase."}]}
        studio._atomic_json(self.audio_path, self.audio)
        plan = self.plan(16)
        self.assertEqual(plan["shots"][0]["end_frame"], 6 * 24)
        self.assertEqual(plan["cut_observations"][0]["priority"], 3)
        self.assertFalse(plan["approved"])
        self.audio["alignment"]["status"] = "unverified"
        studio._atomic_json(self.audio_path, self.audio)
        self.assertEqual(self.plan(16)["cut_observations"], [])

    def _fake_plate(self, latent_path, decoder, plate, tail, keep, width, height, timings=None, progress=None):
        value = load_file(str(latent_path))["video"].float().mean().item()
        plate.write_bytes(f"plate-{value}-{keep}".encode())
        save_file({"image": torch.full((1, 2, 2, 3), value)}, str(tail))

    def test_resume_skips_sampling_and_selected_shot_reruns_continuations_only(self):
        path, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls)), dtype=torch.float16), "audio": torch.zeros(1, 32, 2, 2)}
        audio = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=audio):
            renderer = studio.H3SequenceRender()
            output = renderer.render(**args)
            self.assertEqual(output["ui"]["video_studio"], [{"takes_descriptor_path": output["result"][0]}])
            self.assertEqual(calls, ["a", "b", "c"])
            self.assertIsInstance(output["result"][0], str)
            renderer.render(**args)
            self.assertEqual(calls, ["a", "b", "c"])
            renderer.render(**args, selected_shot_ids='["a"]')
            self.assertEqual(calls, ["a", "b", "c", "a", "b"])
            manifest = studio._read(output["result"][0])
            self.assertTrue(manifest["complete"])
            self.assertFalse(manifest["accepted"])
            self.assertTrue(manifest["shots"][2]["measurements"]["generation_reused"])
            self.assertFalse(manifest["shots"][0]["measurements"]["generation_reused"])
            self.assertIn("decode_and_clean_plate_persistence", manifest["shots"][0]["measurements"]["stages"])

    def test_custom_steps_reach_sampler_and_prevent_reusing_different_settings(self):
        path, args = self._renderer_setup()
        plan_bytes = path.read_bytes()
        calls = []
        def sample(shot, plan, audio, model, clip, reference_vae, audio_vae, recipe, *extra):
            calls.append(recipe["steps"])
            return {"video": torch.zeros(1, 24, 2, 1, 1), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            renderer = studio.H3SequenceRender()
            renderer.render(**args)
            output = renderer.render(**args, sampling_steps=12)
            renderer.render(**args, sampling_steps=12)
        self.assertEqual(calls, [7, 7, 7, 12, 12, 12])
        self.assertEqual(json.loads(output["result"][1])["recipe"]["steps"], 12)
        self.assertEqual(studio.RECIPES["Baseline 7-step"]["steps"], 7)
        self.assertEqual(path.read_bytes(), plan_bytes)
        for steps in (True, 1.5, -1, 101):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "Sampling steps"):
                renderer.render(**args, sampling_steps=steps)

    def test_cancel_after_sample_preserves_latent_and_retry_decodes_it(self):
        _, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.zeros(1, 24, 2, 1, 1), "audio": torch.zeros(1, 32, 2, 2)}
        audio = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_read_audio_slice", return_value=audio):
            with mock.patch.object(studio, "_clean_plate", side_effect=InterruptedError("cancelled")):
                with self.assertRaises(InterruptedError):
                    studio.H3SequenceRender().render(**args)
            with mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate):
                studio.H3SequenceRender().render(**args)
        self.assertEqual(calls, ["a", "b", "c"])

    def test_regeneration_changes_seed_and_picture_while_preserving_other_takes_and_plan(self):
        path, args = self._renderer_setup()
        plan_bytes = path.read_bytes()
        authored_seeds = {shot["id"]: shot["seed"] for shot in studio._read(path)["shots"]}
        calls = []
        def sample(shot, *args):
            calls.append((shot["id"], shot["seed"]))
            return {"video": torch.rand((1, 24, 2, 1, 1), generator=torch.Generator().manual_seed(shot["seed"])), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            output = studio.H3SequenceRender().render(**args)
            original = studio._read(output["result"][0])["shots"]
            self.assertEqual(calls, list(authored_seeds.items()))
            output = studio.H3SequenceRender().render(**args, selected_shot_ids='["a"]')
            replacement = studio._read(output["result"][0])["shots"]
            self.assertEqual([shot_id for shot_id, seed in calls], ["a", "b", "c", "a", "b"])
            for before, after in zip(original[:2], replacement[:2]):
                self.assertNotEqual(before["sha256"], after["sha256"])
                self.assertNotEqual(before["latent_sha256"], after["latent_sha256"])
                self.assertNotEqual(before["provenance"]["effective_seed"], after["provenance"]["effective_seed"])
                self.assertFalse(after["measurements"]["decode_reused"])
            self.assertEqual(original[2]["sha256"], replacement[2]["sha256"])
            self.assertEqual(original[2]["provenance"], replacement[2]["provenance"])
            self.assertEqual(replacement[1]["provenance"]["consumed_tail_sha256"], replacement[0]["tail_path_sha256"])
            for take in replacement:
                report = studio._read(Path(take["latent_path"]).parent / "generation.json")
                self.assertEqual(report["effective_seed"], take["provenance"]["effective_seed"])
                self.assertEqual(report["provenance"]["seed"], authored_seeds[take["id"]])
                self.assertEqual(studio._digest(report["provenance"]), take["provenance"]["generation_identity"])
                self.assertTrue(0 <= report["effective_seed"] < 1 << 64)
            studio.H3SequenceRender().render(**args)
            reused = studio._read(output["result"][0])["shots"]
            self.assertEqual([take["sha256"] for take in reused], [take["sha256"] for take in replacement])
            self.assertEqual([take["provenance"] for take in reused], [take["provenance"] for take in replacement])
            self.assertEqual(len(calls), 5)
            studio.H3SequenceRender().render(**args, selected_shot_ids='["a"]')
            latest = studio._read(output["result"][0])["shots"]
        self.assertEqual([shot_id for shot_id, seed in calls], ["a", "b", "c", "a", "b", "a", "b"])
        for first, second in zip(replacement[:2], latest[:2]):
            self.assertNotEqual(first["provenance"]["effective_seed"], second["provenance"]["effective_seed"])
            self.assertNotEqual(first["sha256"], second["sha256"])
        self.assertEqual(latest[2]["sha256"], original[2]["sha256"])
        for take in original + replacement:
            self.assertEqual(studio._file_hash(take["latent_path"]), take["latent_sha256"])
            self.assertEqual(studio._file_hash(take["path"]), take["sha256"])
        self.assertEqual(path.read_bytes(), plan_bytes)

    def test_selected_later_cut_leaves_other_shots_pending_then_render_all_reuses_review(self):
        path, args = self._renderer_setup()
        plan = self.plan(25, {"brief": "Performance", "shots": [{"id": name, "duration_seconds": 5} for name in "abcde"]})
        plan["approved"] = True
        studio._atomic_json(path, plan)
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls))), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            output = studio.H3SequenceRender().render(**args, selected_shot_ids='["d"]')
            self.assertEqual(calls, ["d"])
            manifest = studio._read(output["result"][0])
            self.assertFalse(manifest["complete"])
            self.assertEqual(manifest["pending_shot_ids"], ["a", "b", "c", "e"])
            self.assertFalse(json.loads(output["result"][1])["complete"])
            reviewed_hash = manifest["shots"][0]["sha256"]
            manifest["shots"][0]["accepted"] = True
            studio._atomic_json(output["result"][0], manifest)
            output = studio.H3SequenceRender().render(**args)
        self.assertEqual(calls, ["d", "a", "b", "c", "e"])
        manifest = studio._read(output["result"][0])
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["pending_shot_ids"], [])
        self.assertTrue(manifest["shots"][3]["accepted"])
        self.assertEqual(manifest["shots"][3]["sha256"], reviewed_hash)
        self.assertTrue(manifest["shots"][3]["measurements"]["generation_reused"])

    def test_selected_continuation_builds_required_chain_and_dependents_only(self):
        path, args = self._renderer_setup()
        plan = self.plan(25, {"brief": "Performance", "shots": [{"id": name, "duration_seconds": 5, "boundary": "continue" if name in "cd" else "cut"} for name in "abcde"]})
        plan["approved"] = True
        studio._atomic_json(path, plan)
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls))), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            output = studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
        self.assertEqual(calls, ["b", "c", "d"])
        manifest = studio._read(output["result"][0])
        self.assertEqual(manifest["pending_shot_ids"], ["a", "e"])
        self.assertEqual([take["id"] for take in manifest["shots"]], ["b", "c", "d"])
        self.assertFalse(manifest["complete"])

    def test_selected_cancel_after_sampling_resumes_decode_and_next_completed_request_rerenders(self):
        _, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append((shot["id"], shot["seed"]))
            return {"video": torch.rand((1, 24, 2, 1, 1), generator=torch.Generator().manual_seed(shot["seed"])), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            with mock.patch.object(studio, "_clean_plate", side_effect=InterruptedError("cancelled during decode")):
                with self.assertRaises(InterruptedError):
                    studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
            attempt_path, = (self.root / "render" / "render_attempts").glob("*.json")
            interrupted = studio._read(attempt_path)
            self.assertEqual(interrupted["seeds"], {"c": calls[0][1]})
            self.assertEqual(interrupted["status"], "running")
            with mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate):
                output = studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
                self.assertEqual(len(calls), 1)
                resumed = studio._read(attempt_path)
                self.assertEqual(resumed["id"], interrupted["id"])
                self.assertEqual(resumed["seeds"], interrupted["seeds"])
                first = studio._read(output["result"][0])["shots"][0]
                self.assertTrue(first["measurements"]["generation_reused"])
                self.assertEqual(first["provenance"]["effective_seed"], calls[0][1])
                output = studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
                replacement = studio._read(output["result"][0])["shots"][0]
                self.assertEqual([shot_id for shot_id, seed in calls], ["c", "c"])
                self.assertNotEqual(calls[0][1], calls[1][1])
                self.assertNotEqual(first["sha256"], replacement["sha256"])

    def test_selected_cancel_during_sampling_resumes_with_the_persisted_seed(self):
        _, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append(shot["seed"])
            if len(calls) == 1:
                raise InterruptedError("cancelled during sampling")
            return {"video": torch.rand((1, 24, 2, 1, 1), generator=torch.Generator().manual_seed(shot["seed"])), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            with self.assertRaises(InterruptedError):
                studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
            output = studio.H3SequenceRender().render(**args, selected_shot_ids='["c"]')
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        take = studio._read(output["result"][0])["shots"][0]
        self.assertEqual(take["provenance"]["effective_seed"], calls[0])

    def test_force_rerender_retains_prior_take_native_latent_bytes(self):
        _, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls))), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            output = studio.H3SequenceRender().render(**args)
            first = studio._read(output["result"][0])["shots"][0]
            output = studio.H3SequenceRender().render(**args, selected_shot_ids='["a"]')
            replacement = studio._read(output["result"][0])["shots"][0]
        self.assertNotEqual(first["latent_sha256"], replacement["latent_sha256"])
        self.assertEqual(studio._file_hash(first["latent_path"]), first["latent_sha256"])
        self.assertEqual(studio._file_hash(replacement["latent_path"]), replacement["latent_sha256"])

    def test_clean_plate_cancel_closes_decoder_and_removes_partial_media(self):
        latent = self.root / "latent.safetensors"
        save_file({"video": torch.ones(1, 24, 2, 1, 1)}, str(latent))
        closed = []
        def decode(samples, max_frames):
            try:
                yield torch.zeros(2, 16, 16, 3)
                raise InterruptedError("cancelled midstream")
            finally:
                closed.append(True)
        plate, tail = self.root / "clean.mkv", self.root / "tail.safetensors"
        with self.assertRaises(InterruptedError):
            studio._clean_plate(latent, types.SimpleNamespace(iter_decode_frames=decode), plate, tail, 4, 16, 16)
        self.assertEqual(closed, [True])
        self.assertFalse(plate.exists())
        self.assertFalse(tail.exists())
        self.assertEqual(list(self.root.glob("*.partial*")), [])
        self.assertTrue(latent.is_file())

    def test_take_retains_consumed_tail_when_generation_report_is_replaced(self):
        _, args = self._renderer_setup()
        calls = []
        def sample(shot, *args):
            calls.append(shot["id"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls))), "audio": torch.zeros(1, 32, 2, 2)}
        guide = {"waveform": torch.zeros(1, 2, 16), "sample_rate": 48000}
        with mock.patch.object(studio, "_sample_shot", side_effect=sample), mock.patch.object(studio, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(studio, "_read_audio_slice", return_value=guide):
            renderer = studio.H3SequenceRender()
            output = renderer.render(**args)
            first = studio._read(output["result"][0])
            parent, child = first["shots"][:2]
            self.assertIsNone(parent["provenance"]["consumed_tail_sha256"])
            self.assertEqual(child["provenance"]["consumed_tail_sha256"], parent["tail_path_sha256"])
            history_path = self.root / "immutable_take_history.json"
            studio._atomic_json(history_path, first)
            for take in first["shots"]:
                take["provenance"].pop("consumed_tail_sha256")
            studio._atomic_json(output["result"][0], first)
            output = renderer.render(**args)
            reused = studio._read(output["result"][0])["shots"][1]
            self.assertEqual(calls, ["a", "b", "c"])
            self.assertEqual(reused["sha256"], child["sha256"])
            self.assertEqual(reused["provenance"]["consumed_tail_sha256"], parent["tail_path_sha256"])
            output = renderer.render(**args, selected_shot_ids='["b"]')
            replacement = studio._read(output["result"][0])["shots"][1]
        old = studio._read(history_path)["shots"][1]
        report = studio._read(Path(replacement["latent_path"]).parent / "generation.json")
        self.assertEqual(old["provenance"]["generation_identity"], replacement["provenance"]["generation_identity"])
        self.assertNotEqual(old["latent_sha256"], replacement["latent_sha256"])
        self.assertEqual(report["latent_path_sha256"], replacement["latent_sha256"])
        self.assertEqual(old["provenance"]["consumed_tail_sha256"], parent["tail_path_sha256"])
        self.assertEqual(studio._file_hash(old["latent_path"]), old["latent_sha256"])


if __name__ == "__main__":
    unittest.main()
