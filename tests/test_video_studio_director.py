from __future__ import annotations

import copy
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
spec = importlib.util.spec_from_file_location("studio_director_fixture", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
studio = importlib.import_module(spec.name + ".video_studio_director")


def native_prompt(seconds=16, count=2, *, transitions=False):
    blocks = []
    for index in range(count):
        milliseconds = round(index * seconds * 1000 / count)
        stamp = f"{milliseconds // 60000:02d}:{milliseconds // 1000 % 60:02d}.{milliseconds % 1000:03d}"
        opening = f"At {stamp}, " + ("the camera cuts to a view where " if transitions and index else "")
        blocks.append(f"[Shot {index + 1}] {opening}<Subject 1> opens door {index + 1}; <Subject 2> hops beside her. "
                      "The camera tracks slowly to the right, revealing the glowing room and maintaining both characters in a stable medium composition. "
                      "The girl lowers her hand as the door comes to rest against the wall; her bunny settles by her shoes. Soft moonlight falls across their unchanged clothes and fur.")
    return studio.director._rebuild_minimax_h3_ref_prompt({
        "subject_definitions": "<Subject 1>: the young girl wearing a blue dress from <Picture 1>.\n<Subject 2>: the small white bunny beside her in <Picture 1>.\n<Audio 1>: the supplied music excerpt used for exact audible timing.",
        "summary": "[reference generation + audio reference] The girl <Subject 1> follows her bunny <Subject 2> through a magical house, timed to <Audio 1>.",
        "retention_analysis": "<Subject 1>: fully_preserved - retain her face, blue dress and drawn proportions.\n<Subject 2>: fully_preserved - retain its white fur and small body.\n<Audio 1>: fully_copy - use the approved music without replacement.",
        "detailed_description": "Anime-inspired 2D hand-drawn cel animation with painted lighting, preserved linework and soft shadows; no live action, photorealism or 3D CGI.\n" + "\n".join(blocks),
        "overall_soundscape": "<Audio 1> guides the movement, with soft room ambience.",
        "non_diegetic_music": "Keep the approved <Audio 1> unchanged.",
    })


def story_response(total=65 * 24, max_seconds=8, observations=()):
    slots = studio._story_slots(total, max_seconds, observations)
    beats = []
    for index, slot in enumerate(slots):
        beats.append({"id": slot["id"], "action": f"They open door {index + 1}, their hands turning the handle and both bodies crossing its threshold into the next room.",
                      "exit_state": {"subjects": "the girl holds the bunny", "location": f"room {index + 1}", "lighting": "soft blue moonlight"},
                      "boundary": "continue" if index else "cut", "cut_reason": ""})
    return {"concept": "A magical quest", "visual_motifs": "Moonlit doors",
            "initial_state": {"subjects": "the girl holds the bunny", "location": "room 0", "lighting": "soft blue moonlight"}, "beats": beats}


def story_plan(total=65 * 24, max_seconds=8, observations=(), roles=("girl and bunny identity",)):
    authority = [{"picture": 1, "role": role, "traits": "the blue dress and white bunny design", "exclude": ""} for role in roles]
    return studio._arc(story_response(total, max_seconds, observations), studio._story_slots(total, max_seconds, observations), authority)


def section_json_response():
    raw = (ROOT / "tests/fixtures/ref2va_six_section_response.txt").read_text(encoding="utf-8")
    manifest = studio._manifest([{"picture": index + 1, "role": role} for index, role in enumerate(("girl", "bunny", "environment"))], True)
    context = studio.director.GemmaContext(user_prompt="An anime girl and bunny travel from a forest to Mars in four shots.",
        images=studio.torch.zeros(3, 8, 8, 3), source="image",
        media_metadata={"minimax_h3_mode": "ref2va", "minimax_h3_reference_manifest": manifest, "duration_seconds": 30})
    target = studio.director.TargetProfileConfig(target_profile="minimax_h3", minimax_h3_mode="ref2va", target_duration_seconds=30,
        minimax_h3_shot_count="4", audio_mode="explicit_sound_design", minimax_h3_dialogue_mode="off")
    return raw, context, target


class DirectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "input"
        self.output = self.root / "output"
        self.input.mkdir()
        self.output.mkdir()
        self.image = self.input / "girl-bunny.png"
        Image.new("RGB", (32, 64), "pink").save(self.image)
        self.song = self.output / "song.wav"
        self.song.write_bytes(b"approved waveform fixture")
        self.audio_path = self.output / "approved.json"
        self.audio = {"schema": "video_studio.audio.v1", "approved": True, "sample_rate": 48000,
            "sample_count": 180 * 48000, "excerpt_start_sample": 12 * 48000, "excerpt_end_sample": 77 * 48000,
            "waveform_sha256": "a" * 64, "master_path": str(self.song), "guide_path": str(self.song), "delivery_path": str(self.song),
            "performance_mode": "Natural", "content_mode": "Vocal", "lyrics": "[Verse]\nFollow the moon\n"}
        studio.audio_tools._write_json(self.audio_path, self.audio)
        self.project = {"creative_brief": "An anime girl discovers a magic world with her bunny.", "brief": "Dream pop", "lyrics": "",
            "references": [{"path": str(self.image), "role": "girl and bunny identity"}], "content_mode": "Vocal", "duration_seconds": 65,
            "song_seconds": 180, "seed": 17, "orientation": "9:16", "max_shot_seconds": 8}
        self.authority = story_plan(192)["reference_authority"]
        for item in (patch.object(studio.audio_tools.folder_paths, "get_input_directory", return_value=str(self.input)),
                     patch.object(studio.audio_tools.folder_paths, "get_output_directory", return_value=str(self.output)),
                     patch.object(studio.torch.cuda, "is_available", return_value=False),
                     patch.object(studio, "_runtime", return_value=SimpleNamespace()),
                     patch.object(studio, "_reference_authority", side_effect=lambda runtime, references, *args:
                                  [{"picture": ref["picture"], "role": role, "traits": "the blue dress and white bunny design", "exclude": ""} for ref in references for role in ref["roles"]]),
                     patch.object(studio, "_runtime_identity", return_value={"model_path": "local/test", "backend": "fixture"})):
            item.start()
            self.addCleanup(item.stop)

    def test_registered_nodes(self):
        self.assertIs(package.NODE_CLASS_MAPPINGS["VideoStudioSongDraft"], studio.VideoStudioSongDraft)
        self.assertIs(package.NODE_CLASS_MAPPINGS["VideoStudioScreenplay"], studio.VideoStudioScreenplay)
        self.assertIs(package.NODE_CLASS_MAPPINGS["VideoStudioFilmDirector"], studio.VideoStudioFilmDirector)

    def test_film_director_cache_reuses_same_identity_and_changes_for_recipe_or_reference(self):
        calls = []

        def fake_json_response(_runtime, prompt, images, _seed, _stage, validate, _tokens, _failure_path, _repair, attempts_out):
            calls.append((prompt, len(images)))
            slots = studio._film_director_slots(24 * 24, 3)
            value = {
                "concept": "A traveler finds a new path.",
                "visual_motifs": "A warm doorway marks each new step.",
                "shots": [
                    {"slot_id": slot["id"], "boundary": "cut" if index == 0 else "continue",
                     "brief": f"The traveler advances through beat {index + 1}.",
                     "direction": f"The traveler advances through beat {index + 1}, passing a warm doorway as the camera tracks beside her and the light shifts across the scene."}
                    for index, slot in enumerate(slots)
                ],
            }
            attempts_out[:] = [1]
            return validate(value)

        project_json = json.dumps(self.project)
        director = studio.VideoStudioFilmDirector()
        output_directory = str(self.output / "video_studio")
        with patch.object(studio, "_json_response", side_effect=fake_json_response) as backend, \
             patch.object(studio, "_runtime_identity", side_effect=lambda runtime=None: {"model_path": "fixture", "backend": "fixture"}), \
             patch.object(studio.director, "_maybe_unload"):
            first = director.direct(project_json, str(self.audio_path), 24.0, 41, output_directory)["result"]
            second = director.direct(project_json, str(self.audio_path), 24.0, 41, output_directory)["result"]
            first_treatment = json.loads(first[1])
            second_treatment = json.loads(second[1])
            self.assertEqual(first[0], second[0])
            self.assertEqual(first_treatment["director"]["request_identity"], second_treatment["director"]["request_identity"])
            self.assertEqual(json.loads(second[3])["director_calls"], 0)
            self.assertEqual(len(first_treatment["shots"]), 3)
            self.assertEqual(studio.director._minimax_h3_ref_sections(first_treatment["shots"][0]["prompt"]) is not None, True)
            self.assertEqual(re.findall(r"\[Shot (\d+)\]", first_treatment["shots"][0]["prompt"]), ["1"])
            self.assertEqual(backend.call_count, 1)

            with patch.object(studio, "_film_director_skill", return_value="A revised film directing recipe."):
                recipe_changed = director.direct(project_json, str(self.audio_path), 24.0, 41, output_directory)["result"]
            recipe_treatment = json.loads(recipe_changed[1])
            self.assertNotEqual(first_treatment["director"]["request_identity"], recipe_treatment["director"]["request_identity"])
            self.assertEqual(backend.call_count, 2)

            changed_image = self.input / "alternate-reference.png"
            Image.new("RGB", (40, 64), "blue").save(changed_image)
            changed_project = {**self.project, "references": [{"path": str(changed_image), "role": "traveler identity"}]}
            reference_changed = director.direct(json.dumps(changed_project), str(self.audio_path), 24.0, 41, output_directory)["result"]
            reference_treatment = json.loads(reference_changed[1])
            self.assertNotEqual(recipe_treatment["director"]["request_identity"], reference_treatment["director"]["request_identity"])
            self.assertEqual(backend.call_count, 3)

    def test_six_section_response_keeps_authored_text_and_passes_real_native_gate(self):
        raw, context, target = section_json_response()
        nodes = studio.director
        sections = nodes._extract_json_object(raw)
        with patch.object(nodes, "_normalize_minimax_h3_prompt", wraps=nodes._normalize_minimax_h3_prompt) as normalize:
            packet, valid, warning = nodes.repair_or_salvage_prompt_packet(raw, context, target)
        self.assertEqual(normalize.call_args_list[0].args[0], nodes._rebuild_minimax_h3_ref_prompt(sections))
        self.assertTrue(valid)
        self.assertEqual(warning, "")
        self.assertIn("ref2va_section_object_to_native_prompt", packet["metadata"]["deterministic_transport_repairs"])
        prompt = packet["minimax_h3_prompt"]
        self.assertEqual(re.findall(r"\[Shot (\d+)\]", prompt), ["1", "2", "3", "4"])
        self.assertEqual(re.findall(r"At (\d{2}:\d{2}\.\d{3})", prompt), ["00:07.500", "00:15.500", "00:24.000"])
        normalized = nodes._minimax_h3_ref_sections(prompt)
        for name in ("subject_definitions", "retention_analysis", "overall_soundscape", "non_diegetic_music"):
            self.assertEqual(normalized[name], sections[name])
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        with patch.object(nodes, "_run_backend_for_packet", return_value=raw) as backend:
            result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True, manage_unload=False)
        self.assertEqual(backend.call_count, 1)
        self.assertTrue(result[6]["ready_for_generation"], result[6]["blocked_reasons"])
        self.assertFalse(result[6]["used_template_fallback"])
        self.assertTrue(result[6]["json_parse_valid"])
        self.assertEqual(studio._validated_chapter_prompt(result[0], 30, context.user_prompt,
            context.media_metadata["minimax_h3_reference_manifest"], 4, "off"), result[0]["minimax_h3_prompt"])

    def test_six_section_transport_rejects_incomplete_ambiguous_and_duplicate_objects(self):
        raw, context, target = section_json_response()
        nodes = studio.director
        sections = nodes._extract_json_object(raw)
        invalid = [
            {key: value for key, value in sections.items() if key != "summary"},
            {**sections, "extra": "unexpected field"},
            {**sections, "summary": "  "},
            {**sections, "summary": ["not a section string"]},
            {**sections, "minimax_h3_prompt": ""},
        ]
        for value in invalid:
            with self.subTest(keys=list(value), summary=value.get("summary")):
                packet, _valid, _warning = nodes.repair_or_salvage_prompt_packet(json.dumps(value), context, target)
                self.assertEqual(packet["minimax_h3_prompt"], "")
                self.assertNotIn("ref2va_section_object_to_native_prompt", packet["metadata"].get("deterministic_transport_repairs", []))
                self.assertTrue(nodes._minimax_h3_prompt_validation_reasons(packet["minimax_h3_prompt"], 30, minimax_h3_mode="ref2va"))
        duplicate = json.dumps(sections)[:-1] + ', "summary": ' + json.dumps(sections["summary"]) + "}"
        with self.assertRaisesRegex(nodes._DuplicatePromptPacketKey, "duplicate JSON key: summary"):
            nodes.repair_or_salvage_prompt_packet(duplicate, context, target)
        other_mode = copy.copy(target)
        other_mode.minimax_h3_mode = "t2va"
        packet, _valid, _warning = nodes.repair_or_salvage_prompt_packet(raw, context, other_mode)
        self.assertEqual(packet["minimax_h3_prompt"], "")

    def test_wrapped_native_prompt_keeps_existing_transport_behavior(self):
        raw, context, target = section_json_response()
        nodes = studio.director
        sections = nodes._extract_json_object(raw)
        wrapped = {"minimax_h3_prompt": nodes._rebuild_minimax_h3_ref_prompt(sections)}
        normal, valid, warning = nodes.repair_or_salvage_prompt_packet(json.dumps(wrapped), context, target)
        ambiguous, _, _ = nodes.repair_or_salvage_prompt_packet(json.dumps({**sections, **wrapped}), context, target)
        converted, _, _ = nodes.repair_or_salvage_prompt_packet(raw, context, target)
        self.assertTrue(valid)
        self.assertEqual(warning, "")
        self.assertEqual(normal["minimax_h3_prompt"], converted["minimax_h3_prompt"])
        self.assertEqual(ambiguous["minimax_h3_prompt"], normal["minimax_h3_prompt"])
        self.assertNotIn("deterministic_transport_repairs", normal["metadata"])
        self.assertNotIn("deterministic_transport_repairs", ambiguous["metadata"])

    def test_authored_slow_push_in_does_not_receive_conflicting_camera_hold(self):
        raw, _context, _target = section_json_response()
        nodes = studio.director
        prompt = nodes._rebuild_minimax_h3_ref_prompt(nodes._extract_json_object(raw))
        repaired, shots = nodes._repair_minimax_h3_unspecified_shot_cameras(prompt, "ref2va")
        self.assertIn("The camera performs a slow push-in on the girl's curious face.", repaired)
        self.assertEqual(repaired, prompt)
        self.assertEqual(shots, [])

    def test_malformed_native_packet_receives_bounded_model_repair_before_readiness(self):
        valid_raw, context, target = section_json_response()
        raw = (ROOT / "tests/fixtures/ref2va_malformed_chapter_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        self.assertIsNone(nodes._extract_json_object(raw))
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        with patch.object(nodes, "_run_backend_for_packet", side_effect=[raw, valid_raw]) as backend:
            result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True, manage_unload=False)
        self.assertEqual(backend.call_count, 2)
        correction = backend.call_args_list[1].args[1]
        self.assertIn(f"BEGIN INVALID MODEL RESPONSE\n{raw}\nEND INVALID MODEL RESPONSE", correction)
        self.assertNotIn(nodes._json_dumps(raw), correction)
        self.assertIn("content-only string values and no headings inside those strings", correction)
        self.assertIn("raw model output whose packet JSON did not parse", correction)
        self.assertTrue(result[6]["ready_for_generation"], result[6]["blocked_reasons"])
        self.assertTrue(result[6]["json_parse_valid"])
        self.assertFalse(result[6]["used_template_fallback"])
        self.assertEqual(result[6]["salvage_warning"], "")
        self.assertEqual(result[6]["minimax_h3_refinement"]["accepted_attempt"], 1)
        self.assertEqual(studio._validated_chapter_prompt(result[0], 30, context.user_prompt,
            context.media_metadata["minimax_h3_reference_manifest"], 4, "off"), result[0]["minimax_h3_prompt"])

    def test_repeated_malformed_repairs_remain_blocked_and_never_use_template_as_source(self):
        _valid_raw, context, target = section_json_response()
        raw = (ROOT / "tests/fixtures/ref2va_malformed_chapter_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        fallback, valid, _warning = nodes.repair_or_salvage_prompt_packet(raw, context, target)
        self.assertFalse(valid)
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        for budget in (0, 1, 2):
            with self.subTest(budget=budget), patch.object(nodes, "_run_backend_for_packet", return_value=raw) as backend:
                result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True,
                    manage_unload=False, max_refinement_attempts_override=budget)
                self.assertEqual(backend.call_count, 1 + budget)
                for repair in backend.call_args_list[1:]:
                    self.assertIn(f"BEGIN INVALID MODEL RESPONSE\n{raw}\nEND INVALID MODEL RESPONSE", repair.args[1])
                    self.assertNotIn(nodes._json_dumps(fallback["minimax_h3_prompt"]), repair.args[1])
                self.assertFalse(result[6]["ready_for_generation"])
                self.assertFalse(result[6]["json_parse_valid"])
                self.assertIn("json_parse_invalid", result[6]["blocked_reasons"])
                with self.assertRaisesRegex(ValueError, "complete strict JSON"):
                    studio._validated_chapter_prompt(result[0], 30, context.user_prompt,
                        context.media_metadata["minimax_h3_reference_manifest"], 4, "off")

    def test_malformed_ref2va_repair_shape_is_six_strings_on_both_attempts(self):
        raw = (ROOT / "tests/fixtures/ref2va_malformed_chapter_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        for strict_retry in (False, True):
            prompt = nodes._build_minimax_h3_refinement_prompt("Anime story", raw, 30, "explicit_sound_design",
                ["json_parse_invalid"], "ref2va", strict_retry=strict_retry, minimax_h3_shot_count="4")
            output = nodes._extract_json_object(prompt[prompt.rfind(nodes.FINAL_JSON_OPEN):])
            self.assertEqual(set(output), set(nodes._MINIMAX_H3_REF_FIELDS))
            self.assertTrue(all(isinstance(value, str) for value in output.values()))
            self.assertNotIn("containing one minimax_h3_prompt string", prompt)
            self.assertNotIn("The rewritten minimax_h3_prompt must contain exactly", prompt)
            self.assertNotIn("Emit each exact heading once", prompt)
            self.assertIn(raw, prompt)

    def test_actual_shot_marker_escape_repair_preserves_content_and_passes_native_gate(self):
        _valid_raw, context, target = section_json_response()
        raw = (ROOT / "tests/fixtures/ref2va_shot_escape_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        expected_raw = raw.replace(r"\ [Shot 1]", " [Shot 1]").replace(r"\[Shot 2]", "[Shot 2]")
        sections = nodes._extract_json_object(expected_raw)
        transported, repairs = nodes._repair_h3_native_tag_json_escapes(raw, "ref2va")
        self.assertEqual(transported["minimax_h3_prompt"], nodes._rebuild_minimax_h3_ref_prompt(sections))
        self.assertIn("removed_invalid_h3_shot_marker_json_escape:2", repairs)
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        with patch.object(nodes, "_run_backend_for_packet", return_value=raw) as backend:
            result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True, manage_unload=False)
        self.assertEqual(backend.call_count, 1)
        self.assertTrue(result[6]["ready_for_generation"], result[6]["blocked_reasons"])
        self.assertTrue(result[6]["json_parse_valid"])
        self.assertFalse(result[6]["model_output_json_parse_valid"])
        self.assertFalse(result[6]["used_template_fallback"])
        self.assertIn("removed_invalid_h3_shot_marker_json_escape:2", result[6]["deterministic_transport_repairs"])
        prompt = studio._validated_chapter_prompt(result[0], 30, context.user_prompt,
            context.media_metadata["minimax_h3_reference_manifest"], 4, "off")
        self.assertEqual(re.findall(r"\[Shot (\d+)\]", prompt), ["1", "2", "3", "4"])
        self.assertEqual(re.findall(r"At (\d{2}:\d{2}\.\d{3})", prompt), ["00:07.458", "00:15.875", "00:24.833"])

    def test_shot_escape_repair_rejects_unrelated_escapes_and_preserves_valid_backslashes(self):
        raw = (ROOT / "tests/fixtures/ref2va_shot_escape_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        unrelated = raw.replace("brown hair", r"brown\q hair")
        self.assertEqual(nodes._repair_h3_native_tag_json_escapes(unrelated, "ref2va"), (None, []))
        valid_backslash = raw.replace(r"\[Shot 2]", r"\\[Shot 2]")
        packet, repairs = nodes._repair_h3_native_tag_json_escapes(valid_backslash, "ref2va")
        self.assertIn(r"\[Shot 2]", packet["minimax_h3_prompt"])
        self.assertIn("removed_invalid_h3_shot_marker_json_escape:1", repairs)
        self.assertEqual(nodes._repair_h3_native_tag_json_escapes(raw, "t2va"), (None, []))
        original = (ROOT / "tests/fixtures/ref2va_malformed_chapter_response.txt").read_text(encoding="utf-8")
        self.assertEqual(nodes._repair_h3_native_tag_json_escapes(original, "ref2va"), (None, []))

    def test_shot_escape_repair_requires_complete_exact_envelope(self):
        raw = (ROOT / "tests/fixtures/ref2va_shot_escape_response.txt").read_text(encoding="utf-8")
        nodes = studio.director
        sections = nodes._extract_json_object(raw.replace(r"\ [Shot 1]", " [Shot 1]").replace(r"\[Shot 2]", "[Shot 2]"))
        cases = [
            {**sections, "extra": "unexpected"},
            {key: value for key, value in sections.items() if key != "summary"},
            {**sections, "summary": []},
        ]
        for value in cases:
            encoded = json.dumps(value).replace("[Shot 1]", r"\[Shot 1]")
            self.assertEqual(nodes._repair_h3_native_tag_json_escapes(encoded, "ref2va"), (None, []))
        duplicate = json.dumps(sections)[:-1] + ', "summary": "duplicate"}'
        self.assertEqual(nodes._repair_h3_native_tag_json_escapes(duplicate.replace("[Shot 1]", r"\[Shot 1]"), "ref2va"), (None, []))
        wrapped = json.dumps({"minimax_h3_prompt": nodes._rebuild_minimax_h3_ref_prompt(sections)}).replace("[Shot 1]", r"\[Shot 1]")
        packet, repairs = nodes._repair_h3_native_tag_json_escapes(wrapped, "ref2va")
        self.assertEqual(packet["minimax_h3_prompt"], nodes._rebuild_minimax_h3_ref_prompt(sections))
        self.assertIn("removed_invalid_h3_shot_marker_json_escape:1", repairs)

    def test_failed_repair_returns_last_raw_and_bounds_attempt_diagnostics(self):
        _valid_raw, context, target = section_json_response()
        raw = (ROOT / "tests/fixtures/ref2va_malformed_chapter_response.txt").read_text(encoding="utf-8")
        last_raw = raw.replace("soft music", "quiet music") + "\n" + "x" * 25000
        nodes = studio.director
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        with patch.object(nodes, "_run_backend_for_packet", side_effect=[raw, last_raw]) as backend:
            result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True,
                manage_unload=False, max_refinement_attempts_override=1)
        self.assertEqual(backend.call_count, 2)
        self.assertEqual(result[1], last_raw)
        report = result[6]["minimax_h3_refinement"]
        self.assertEqual(report["raw_response_source"], "last_rejected_model_response")
        self.assertEqual(report["attempts"][0]["raw_response"], last_raw[:24000])
        self.assertEqual(report["attempts"][0]["raw_response_chars"], len(last_raw))
        self.assertFalse(report["attempts"][0]["json_parse_valid"])
        self.assertTrue(report["attempts"][0]["salvage_warning"])
        self.assertFalse(result[6]["ready_for_generation"])

    def test_empty_native_response_does_not_start_a_template_rewrite(self):
        _raw, context, target = section_json_response()
        nodes = studio.director
        runtime = nodes.RuntimeConfig("local/test", "transformers_inprocess", "auto", "none", True, "keep_loaded", 0, status={"ready": True})
        with patch.object(nodes, "_run_backend_for_packet", return_value="") as backend:
            result = nodes._run_generation_packet_legacy(runtime, context, target, runtime_required=True, manage_unload=False)
        self.assertEqual(backend.call_count, 1)
        self.assertFalse(result[6]["ready_for_generation"])

    def test_h3_connected_audio_is_model_visible_without_ltx_controls(self):
        report = {"pulse": "slow", "chapter_start_seconds": 12, "musical_events": [{"seconds": 5.5}]}
        context = studio.director._context_with_measured_audio_report(studio.director.GemmaContext(user_prompt="A dancer"), report)
        context.media_metadata["ltx_camera_capability"] = "stable"
        visible = studio.director._model_visible_media_metadata(context.media_metadata, "minimax_h3")
        self.assertEqual(visible["measured_audio_report"], report)
        self.assertNotIn("ltx_camera_capability", visible)
        prompt = studio.director._build_model_prompt("A dancer", "", "minimax_h3", context.media_metadata)
        self.assertIn("5.5", prompt)
        self.assertIn("excerpt timing as authoritative", prompt)
        self.assertNotIn("No decoded song measurement is connected", prompt)

    def test_song_draft_uses_full_duration_and_keeps_exact_supplied_lyrics(self):
        project = {**self.project, "lyrics": "[Verse]\nMoonlight, don't fade.\n"}
        value = {"brief": "Dream pop with a resolved outro", "lyrics": project["lyrics"], "concept": "A tender magical adventure", "section_outline": ["Intro", "Verse", "Chorus", "Bridge", "Outro"]}
        with patch.object(studio, "_json_response", return_value=value) as backend:
            path, draft_json = studio.VideoStudioSongDraft().draft(json.dumps(project), str(self.output))["result"]
            repeated = studio.VideoStudioSongDraft().draft(json.dumps(project), str(self.output))["result"]
        self.assertEqual(backend.call_count, 1)
        self.assertEqual(repeated[0], path)
        draft = json.loads(draft_json)
        self.assertEqual(draft["song_seconds"], 180)
        self.assertEqual(draft["lyrics"], project["lyrics"])
        self.assertFalse(draft["approved"])
        self.assertIn("Never shorten the song", backend.call_args.args[1])
        self.assertIn('section_outline (array of strings', backend.call_args.args[1])
        self.assertIn('Do not put objects inside section_outline', backend.call_args.args[1])
        self.assertTrue(backend.call_args.args[-1].name.endswith(".failure.json"))
        with self.assertRaisesRegex(ValueError, "exactly"):
            studio._song_draft({**value, "lyrics": "Moonlight"}, project)
        with self.assertRaisesRegex(ValueError, "array of nonempty strings.*Do not use objects"):
            studio._song_draft({**value, "section_outline": [{"section": "Intro", "intention": "quiet guitar"}]}, project)

    def test_vocal_and_instrumental_song_drafts_remain_distinct(self):
        value = {"brief": "Cinematic instrumental", "lyrics": "", "concept": "Moonlit journey", "section_outline": ["Intro", "Build", "Outro"]}
        self.assertEqual(studio._song_draft(value, {"content_mode": "Instrumental"})["lyrics"], "")
        with self.assertRaisesRegex(ValueError, "requires complete lyrics"):
            studio._song_draft(value, {"content_mode": "Vocal"})
        with self.assertRaisesRegex(ValueError, "no lyrics"):
            studio._song_draft({**value, "lyrics": "Hello"}, {"content_mode": "Instrumental"})

    def test_both_native_music_prompts_receive_the_outline_and_exact_lyrics(self):
        lyrics = "[Verse]\nCamino contigo, bajo la luna.\n"
        value = {"brief": "Cinematic Spanish pop", "lyrics": lyrics, "concept": "A moonlit journey",
                 "section_outline": ["Intro: quiet piano", "Verse: intimate vocal", "Chorus: full strings", "Outro: resolved piano cadence"]}
        project = {"content_mode": "Vocal", "lyrics": lyrics}
        draft = studio._song_draft(value, project)
        self.assertEqual(studio._song_draft(draft, project), draft)
        self.assertEqual(draft["brief"].count("Section outline:"), 1)
        prompts = studio.audio_tools._prompts(draft["brief"], draft["lyrics"], "Vocal", 180, 108, "D minor", "4", "es")
        for engine_prompt in (prompts["ace_tags"], prompts["music3_caption"]):
            for section in value["section_outline"]:
                self.assertIn(section, engine_prompt)
        self.assertEqual(prompts["lyrics"], lyrics)
        self.assertEqual(draft["section_outline"], value["section_outline"])

    def test_native_shots_retain_subjects_style_and_rebase_their_local_clock(self):
        shots = studio._chapter_shots(native_prompt(), 720, 1104)
        self.assertEqual([(item["start_frame"], item["end_frame"]) for item in shots], [(720, 912), (912, 1104)])
        self.assertIn("door 1", shots[0]["prompt"])
        self.assertIn("door 2", shots[1]["prompt"])
        self.assertNotIn("door 1", shots[1]["prompt"])
        self.assertNotIn("[Shot 1] At", shots[1]["prompt"])
        self.assertNotIn("At 00:08.000", shots[1]["prompt"])
        self.assertIn("<Subject 2>", shots[1]["prompt"])
        self.assertIn("Anime-inspired", shots[1]["prompt"])
        self.assertEqual(len(studio.director._minimax_h3_ref_sections(shots[1]["prompt"])), 6)
        for shot in shots:
            reasons = studio.director._minimax_h3_prompt_validation_reasons(shot["prompt"], (shot["end_frame"] - shot["start_frame"]) / 24,
                user_prompt="Anime-inspired girl and bunny", minimax_h3_mode="ref2va", minimax_h3_shot_count="1",
                reference_manifest="<Picture 1>: girl and bunny visual reference.\n<Audio 1>: approved music excerpt.")
            self.assertEqual(reasons, [])

    def test_story_slots_cover_short_and_long_projects_without_later_window_splits(self):
        for total in (24, 8 * 24, 60 * 24, 65 * 24, 180 * 24):
            with self.subTest(total=total):
                slots = studio._story_slots(total, 8, [])
                self.assertEqual(slots[0]["start_frame"], 0)
                self.assertEqual(slots[-1]["end_frame"], total)
                self.assertEqual([slot["start_frame"] for slot in slots[1:]], [slot["end_frame"] for slot in slots[:-1]])
                self.assertTrue(all(0 < slot["end_frame"] - slot["start_frame"] <= 192 for slot in slots))
                self.assertEqual(len({slot["id"] for slot in slots}), len(slots))
        observations = [{"frame": 183, "priority": 2, "strength": 1.0}]
        slots = studio._story_slots(1440, 8, observations)
        self.assertEqual(slots[0]["end_frame"], 183)
        self.assertEqual(len(slots), 8)
        for maximum in (0, float("nan"), 16):
            with self.assertRaisesRegex(ValueError, "between five and fifteen"):
                studio._story_slots(1440, maximum, [])

    def test_dynamic_pacing_and_exact_counts_keep_generation_and_chapters_bounded(self):
        cases = ((15, 8, 5, None, 3), (30, 8, 5, None, 6), (90, 8, 7.5, None, 12),
                 (180, 8, 7.5, None, 24), (600, 8, 8, None, 75), (60, 15, 12, None, 5),
                 (15, 15, 8, 1, 1), (90, 15, 8, 7, 7), (90, 8, 8, 30, 30), (1.1, 8, 1, None, 1),
                 (386 / 24, 8.03, 8.03, None, 3))
        for duration, maximum, target, requested, expected in cases:
            with self.subTest(duration=duration, maximum=maximum, target=target, requested=requested):
                total = round(duration * 24)
                observations = [{"frame": frame, "priority": 2, "strength": 1} for frame in range(24, total, 71)]
                slots = studio._story_slots(total, maximum, observations, target_seconds=target, shot_count=requested)
                self.assertEqual(len(slots), expected)
                self.assertEqual(slots[0]["start_frame"], 0)
                self.assertEqual(slots[-1]["end_frame"], total)
                self.assertTrue(all(24 <= slot["end_frame"] - slot["start_frame"] <= maximum * 24 for slot in slots))
                self.assertEqual([slot["start_frame"] for slot in slots[1:]], [slot["end_frame"] for slot in slots[:-1]])
                for chapter in range(1, slots[-1]["chapter"] + 1):
                    group = [slot for slot in slots if slot["chapter"] == chapter]
                    self.assertLessEqual(len(group), 4)
                    self.assertLessEqual(group[-1]["end_frame"] - group[0]["start_frame"], studio.CHAPTER_FRAMES)

    def test_invalid_custom_count_is_rejected_before_loading_director(self):
        for count in (0, 1, 66, True, 9.5, None):
            project = {**self.project, "shot_count_mode": "custom", "shot_count": count}
            with self.subTest(count=count), patch.object(studio, "_runtime") as runtime, self.assertRaisesRegex(ValueError, "shot count|shots"):
                studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))
            runtime.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Target shot length"):
            studio._story_slots(360, 15, [], target_seconds=16)

    def test_custom_count_reaches_native_prompts_and_sequence_without_extra_splits(self):
        total, count = 60 * 24, 5
        slots = studio._story_slots(total, 15, [], shot_count=count)
        response = story_response(total)
        response["beats"] = [{**response["beats"][index], "id": slot["id"]} for index, slot in enumerate(slots)]
        arc = studio._arc(response, slots, self.authority)
        project = {**self.project, "duration_seconds": 60, "max_shot_seconds": 15, "shot_count_mode": "custom", "shot_count": count}
        calls = []
        def generate(runtime, context, target, *args, **kwargs):
            calls.append((context.user_prompt, int(target.minimax_h3_shot_count)))
            return (json.dumps({"minimax_h3_prompt": native_prompt(target.target_duration_seconds, int(target.minimax_h3_shot_count), transitions=True),
                                "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}),)
        with patch.object(studio, "_json_response", return_value=arc), patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", side_effect=generate):
            _, treatment_json = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"]
        treatment = json.loads(treatment_json)
        self.assertEqual(sum(row[1] for row in calls), count)
        self.assertTrue(all(f"Author exactly {row[1]} native camera shots" in row[0] for row in calls))
        self.assertEqual(len(treatment["shots"]), count)
        sequence = studio.sequence.build_sequence(str(self.audio_path), treatment_json, json.dumps(project["references"]), duration_seconds=60, max_shot_seconds=15)
        self.assertEqual(len(sequence["shots"]), count)
        self.assertEqual(sequence["total_frames"], total)
        self.assertEqual([row["id"] for row in sequence["shots"]], [row["id"] for row in treatment["shots"]])

    def test_changed_pacing_uses_a_new_screenplay_checkpoint(self):
        project = {**self.project, "duration_seconds": 15}
        def outline(runtime, prompt, media, seed, label, validate, *args):
            shape = json.loads(prompt.split("\nRequired JSON shape:\n", 1)[1])
            shape["initial_state"] = {"subjects": "the girl holds the bunny", "location": "room 0", "lighting": "soft blue moonlight"}
            for index, beat in enumerate(shape["beats"]):
                beat["action"] = f"They open door {index + 1} and cross into the next room."
                beat["exit_state"] = {"subjects": "the girl holds the bunny", "location": f"room {index + 1}", "lighting": "soft blue moonlight"}
            return validate(shape)
        def generate(runtime, context, target, *args, **kwargs):
            return (json.dumps({"minimax_h3_prompt": native_prompt(target.target_duration_seconds, int(target.minimax_h3_shot_count), transitions=True),
                                "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}),)
        with patch.object(studio, "_json_response", side_effect=outline), patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", side_effect=generate):
            first = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"]
            old_bytes = Path(first[0]).read_bytes()
            second = studio.VideoStudioScreenplay().write(json.dumps({**project, "target_shot_seconds": 5}), str(self.audio_path), str(self.output))["result"]
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(len(json.loads(first[1])["shots"]), 2)
        self.assertEqual(len(json.loads(second[1])["shots"]), 3)
        self.assertEqual(Path(first[0]).read_bytes(), old_bytes)

    def test_story_outline_requires_ordered_coverage_new_actions_and_continuous_states(self):
        slots = studio._story_slots(1440, 8, [])
        plan = story_response(1440)
        self.assertEqual([beat["boundary"] for beat in plan["beats"]], ["cut"] + ["continue"] * 7)
        for change, message in (("missing", "exactly"), ("reorder", "IDs"), ("repeat", "repeats"), ("state", "story state"), ("cut", "cut_reason")):
            draft = copy.deepcopy(plan)
            if change == "missing": draft["beats"].pop()
            if change == "reorder": draft["beats"][1]["id"] = draft["beats"][0]["id"]
            if change == "repeat": draft["beats"][1]["action"] = draft["beats"][0]["action"]
            if change == "state": draft["beats"][1]["exit_state"].pop("location")
            if change == "cut": draft["beats"][1]["boundary"] = "cut"
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                studio._arc(draft, slots, self.authority)
        plan["beats"][2].update(boundary="cut", cut_reason="Match cut through the doorway to the next room.", opening_state=plan["beats"][1]["exit_state"])
        self.assertEqual(studio._arc(plan, slots, self.authority)["beats"][2]["boundary"], "cut")

    def test_live_arc_id_padding_keeps_host_frames_and_does_not_repair_creative_fields(self):
        # Exact IDs from rejected live arc 0aa47660, attempt 2; only its transport error is exercised here.
        ids = ["shot_000000000", "shot_000000179", "shot_000000361", "shot_000000549",
               "shot_000000720", "shot_000000899", "shot_0000001074", "shot_0000001261"]
        observations = [{"frame": int(value[5:]), "priority": 2, "strength": 1.0} for value in ids[1:]]
        slots = studio._story_slots(1440, 8, observations)
        draft = story_response(1440, observations=observations)
        for beat, supplied_id in zip(draft["beats"], ids):
            beat["id"] = supplied_id
        original = copy.deepcopy(draft)
        result = studio._arc(draft, slots, self.authority)
        self.assertEqual([beat["id"] for beat in result["beats"]], [slot["id"] for slot in slots])
        self.assertEqual([beat["start_frame"] for beat in result["beats"]], [int(value[5:]) for value in ids])
        self.assertEqual(draft, original)
        for before, after in zip(original["beats"], result["beats"]):
            self.assertEqual({key: value for key, value in before.items() if key != "id"},
                             {key: after[key] for key in before if key != "id"})
        for wrong_id in ("shot_000001075", ids[5], "shot_1074.0", "scene_1074", "shot_+1074", "shot_１０７４", None):
            broken = copy.deepcopy(draft)
            broken["beats"][6]["id"] = wrong_id
            with self.subTest(wrong_id=wrong_id), self.assertRaisesRegex(ValueError, "IDs"):
                studio._arc(broken, slots, self.authority)
        broken = copy.deepcopy(draft)
        broken["beats"][6]["action"] = ""
        with self.assertRaisesRegex(ValueError, "nonempty action"):
            studio._arc(broken, slots, self.authority)

    def test_director_merges_repeated_picture_roles_before_model_and_treatment_handoff(self):
        project = {**self.project, "duration_seconds": 8, "references": [
            {"path": str(self.image), "role": "girl and bunny identity"},
            {"path": str(self.image), "role": "environment"}]}
        captured = []
        def generate(runtime, context, target, *args, **kwargs):
            captured.append(context)
            return (json.dumps({"minimax_h3_prompt": native_prompt(8, 1),
                                "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}),)
        with patch.object(studio, "_json_response", return_value=story_plan(192, roles=("girl and bunny identity", "environment"))) as outline, patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", side_effect=generate):
            _path, treatment_json = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"]
        arc_prompt = outline.call_args.args[1]
        skeleton = json.loads(arc_prompt.split("\nRequired JSON shape:\n", 1)[1])
        self.assertNotIn("reference_authority", skeleton)
        supplied = json.loads(arc_prompt.split("\nFixed reference descriptions:\n", 1)[1].split("\nApproved lyrics", 1)[0])
        self.assertEqual([(row["picture"], row["role"]) for row in supplied], [(1, "girl and bunny identity"), (1, "environment")])
        self.assertEqual(skeleton["beats"][0]["id"], "shot_000000000")
        self.assertEqual(set(skeleton["beats"][0]), {"id", "action", "exit_state", "boundary", "cut_reason"})
        self.assertEqual(set(skeleton["initial_state"]), {"subjects", "location", "lighting"})
        self.assertIn("illumination do not constrain the story", arc_prompt)
        self.assertIn("start automatically at the preceding exit_state", arc_prompt)
        self.assertIn("do not hide subjects or handled objects needed by the next action", arc_prompt)
        self.assertIn("exactly 1 ordered beats", arc_prompt)
        self.assertIsNone(outline.call_args.args[2])
        self.assertEqual(outline.call_count, 1)
        self.assertEqual(len(captured[0].images), 1)
        manifest = captured[0].media_metadata["minimax_h3_reference_manifest"]
        self.assertIn("For girl and bunny identity", manifest)
        self.assertIn("For environment", manifest)
        self.assertNotIn("<Picture 2>", manifest)
        treatment = json.loads(treatment_json)
        self.assertEqual(len(treatment["shots"][0]["references"]), 1)
        plan = studio.sequence.build_sequence(str(self.audio_path), treatment_json, json.dumps(project["references"]), duration_seconds=8)
        self.assertEqual(len(plan["shots"][0]["references"]), 1)
        self.assertNotIn("<Picture 2>", plan["shots"][0]["prompt"])

    def test_normalized_director_references_preserve_role_membership_on_reuse(self):
        project = {"references": [{"path": str(self.image), "role": "stale display", "roles": ["girl; blue dress", "environment"]}]}
        refs = studio._references(project)
        self.assertEqual(refs[0]["roles"], ["girl; blue dress", "environment"])
        self.assertEqual(refs, studio._references({"references": refs}))
        for roles in ([], "girl", [None]):
            with self.subTest(roles=roles), self.assertRaisesRegex(ValueError, "role labels"):
                studio._references({"references": [{"path": str(self.image), "roles": roles}]})

    def test_arc_keeps_focused_source_authority_instead_of_model_reassignment(self):
        references = [{"picture": 1, "roles": ["girl", "environment"]}, {"picture": 2, "roles": ["bunny"]}]
        authority = [
            {"picture": 1, "role": "girl", "traits": "long brown hair and red overalls", "exclude": "the other girl's wardrobe"},
            {"picture": 1, "role": "environment", "traits": "oak trees and mossy trunks", "exclude": "incidental cast and source daylight"},
            {"picture": 2, "role": "bunny", "traits": "white fur, upright ears and a red bow", "exclude": "the pictured girl"},
        ]
        draft = story_response(192)
        draft["reference_authority"] = [{"picture": 1, "role": "bunny", "traits": "cream floppy-eared bunny"}]
        plan = studio._arc(draft, studio._story_slots(192, 8, []), authority)
        self.assertEqual(plan["reference_authority"], authority)
        manifest = studio._manifest(references, True, plan["reference_authority"])
        self.assertIn("<Picture 1>: For girl, retain long brown hair", manifest)
        self.assertIn("<Picture 2>: For bunny, retain white fur", manifest)
        self.assertIn("exclude the pictured girl", manifest)
        self.assertNotIn("cream floppy-eared", manifest)
        self.assertIn("Source framing, pose and illumination are not carried forward", manifest)

    def test_continue_derives_exact_state_and_handoff_without_repeated_model_fields(self):
        slots = studio._story_slots(384, 8, [])
        draft = story_response(384)
        draft["beats"][0]["action"] += " The door's glow turns the blue moonlight warm amber."
        draft["beats"][0]["exit_state"]["lighting"] = "warm amber light from the doorway"
        draft["beats"][1]["entry_state"] = {"subjects": "wrong actor", "location": "source image", "lighting": "daylight"}
        plan = studio._arc(draft, slots, self.authority)
        first, second = plan["beats"]
        self.assertEqual(first["entry_state"], draft["initial_state"])
        self.assertEqual(second["entry_state"], first["exit_state"])
        self.assertEqual(second["entry_state"]["lighting"], "warm amber light from the doorway")
        self.assertIn(first["exit_state"]["subjects"], first["handoff"])
        self.assertIn("objects needed for the next action visible", first["handoff"])
        self.assertNotIn(second["action"], first["handoff"])
        self.assertEqual(second["handoff"], "")
        self.assertNotIn("visible_requirements", first)
        second["entry_state"]["subjects"] = "edited separately"
        self.assertNotEqual(first["exit_state"]["subjects"], second["entry_state"]["subjects"])

    def test_deliberate_cut_requires_its_own_opening_state_and_removes_prior_handoff(self):
        slots = studio._story_slots(384, 8, [])
        draft = story_response(384)
        draft["beats"][1].update(boundary="cut", cut_reason="A deliberate edit to the courtyard.")
        with self.assertRaisesRegex(ValueError, "story state"):
            studio._arc(draft, slots, self.authority)
        opening = {"subjects": "the girl holds the bunny by the gate", "location": "stone courtyard", "lighting": "soft blue moonlight"}
        draft["beats"][1]["opening_state"] = opening
        plan = studio._arc(draft, slots, self.authority)
        self.assertEqual(plan["beats"][1]["entry_state"], opening)
        self.assertEqual(plan["beats"][0]["handoff"], "")
        draft["beats"][1]["boundary"] = "continue"
        with self.assertRaisesRegex(ValueError, "only for a later deliberate cut"):
            studio._arc(draft, slots, self.authority)
        for key in ("action", "exit_state"):
            broken = story_response(384)
            broken["beats"][-1].pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                studio._arc(broken, slots, self.authority)

    def test_rejected_arc_attempts_save_invalid_json_errors_and_seeds_without_accepting_a_draft(self):
        second = story_response(192)
        second["beats"][0].pop("action")
        second["unused_response_padding"] = "x" * 25000
        raw = ['{"beats":[{exit_state":{}}]}', json.dumps(second)]
        failure = self.output / "failed_arc.json"
        validate = lambda value: studio._arc(value, studio._story_slots(192, 8, []), self.authority)
        with patch.object(studio.director, "_run_backend_detailed", side_effect=[SimpleNamespace(decoded_text=value) for value in raw]) as backend, patch.object(studio.director, "_maybe_unload") as unload:
            with self.assertRaisesRegex(ValueError, "action.*Diagnostic saved"):
                studio._json_response(SimpleNamespace(), "Write the story", None, 17, "screenplay arc", validate, 3072, failure)
        saved = json.loads(failure.read_text())
        self.assertEqual(saved["schema"], "video_studio.director_failure.v1")
        self.assertEqual(saved["stage"], "screenplay arc")
        self.assertEqual([item["attempt"] for item in saved["attempts"]], [1, 2])
        self.assertEqual([item["seed"] for item in saved["attempts"]], [17, 18])
        self.assertIn("invalid JSON", saved["attempts"][0]["error"])
        self.assertIn("nonempty action", saved["attempts"][1]["error"])
        self.assertEqual(saved["attempts"][0]["raw_response"], raw[0])
        self.assertEqual(saved["attempts"][1]["raw_response"], raw[1][:24000])
        self.assertEqual(saved["attempts"][1]["raw_response_chars"], len(raw[1]))
        self.assertEqual(backend.call_count, 2)
        unload.assert_called_once()
        self.assertFalse(list(self.output.rglob("arc.json")))

    def test_successful_arc_repair_keeps_only_rejected_attempt_diagnostics(self):
        good = story_response(192)
        bad = copy.deepcopy(good)
        bad["beats"][0].pop("action")
        failure = self.output / "failed_arc.json"
        validate = lambda value: studio._arc(value, studio._story_slots(192, 8, []), self.authority)
        with patch.object(studio.director, "_run_backend_detailed", side_effect=[SimpleNamespace(decoded_text=json.dumps(value)) for value in (bad, good)]), patch.object(studio.director, "_maybe_unload"):
            accepted = studio._json_response(SimpleNamespace(), "Write the story", None, 17, "screenplay arc", validate, 3072, failure)
        self.assertEqual(accepted["beats"][0]["handoff"], "")
        self.assertEqual(len(json.loads(failure.read_text())["attempts"]), 1)

    def test_local_prompts_preserve_visible_action_handoff_and_remove_future_audio_context(self):
        plan = story_plan(384)
        plan["reference_authority"][0]["exclude"] = "alternate clothing from <Picture 1>"
        plan["beats"][0]["action"] += " Both hands and the turning door handle stay visible through the opening movement."
        fields = studio.director._minimax_h3_ref_sections(native_prompt())
        fields["overall_soundscape"] = "Wind over Martian sand and crystal-shattering effects accompany the later transformation."
        fields["non_diegetic_music"] = "A new orchestral score rises when the forest transforms."
        shots = studio._chapter_shots(studio.director._rebuild_minimax_h3_ref_prompt(fields), 0, 384, plan["beats"], plan["reference_authority"])
        for index, shot in enumerate(shots):
            local = studio.director._minimax_h3_ref_sections(shot["prompt"])
            self.assertIn(plan["beats"][index]["action"], local["summary"])
            self.assertIn("soft blue moonlight", local["summary"])
            self.assertNotIn("{'subjects'", shot["prompt"])
            self.assertIn("exclude alternate clothing from <Picture 1>", local["retention_analysis"])
            self.assertNotIn("Martian sand", shot["prompt"])
            self.assertNotIn("forest transforms", shot["prompt"])
            self.assertIn("supplied <Audio 1>", local["overall_soundscape"])
            self.assertIn("voice-only reference does not request background music", local["non_diegetic_music"])
            errors = studio.director._minimax_h3_prompt_validation_reasons(shot["prompt"], 8,
                user_prompt=self.project["creative_brief"], audio_mode="explicit_sound_design", minimax_h3_mode="ref2va",
                reference_manifest="<Picture 1>: girl and bunny identity.\n<Audio 1>: approved soundtrack excerpt; exact performance timing and audible content authority.",
                minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off")
            self.assertEqual(errors, [])
        self.assertIn(plan["beats"][0]["handoff"], shots[0]["prompt"])
        self.assertNotIn(plan["beats"][1]["action"], shots[0]["prompt"])
        voice = {**self.audio, "performance_mode": "On-screen dialogue", "alignment": {"status": "verified", "sample_rate": 48000,
                 "events": [{"start_sample": 13 * 48000, "end_sample": 14 * 48000, "text": "Hello there"}]}}
        studio.audio_tools._write_json(self.audio_path, voice)
        sequence = studio.sequence.build_sequence(str(self.audio_path), json.dumps({"brief": self.project["creative_brief"], "shots": shots}),
                                                  json.dumps(self.project["references"]), duration_seconds=16)
        first, second = studio.sequence.compile_reviewed_shots(sequence, str(self.audio_path))["shots"]
        self.assertIn('"start_seconds":1.0', first["prompt"])
        self.assertIn("Hello there", first["prompt"])
        self.assertIn("no audible aligned words", second["prompt"])
        for shot in (first, second):
            self.assertIn("voice-only reference", shot["prompt"])
            self.assertNotIn("new orchestral score", shot["prompt"])

    def test_allotted_beats_localize_summary_and_preserve_intentional_boundaries(self):
        beats = story_plan(24 * 24)["beats"]
        beats[2].update(boundary="cut", cut_reason="Match cut through the doorway.")
        prompt = native_prompt(24, 3).replace("<Subject 1> opens", "the shot cuts to: <Subject 1> opens")
        shots = studio._chapter_shots(prompt, 0, 576, beats)
        self.assertEqual([shot["boundary"] for shot in shots], ["cut", "continue", "cut"])
        for index, shot in enumerate(shots):
            fields = studio.director._minimax_h3_ref_sections(shot["prompt"])
            self.assertIn(beats[index]["action"], fields["summary"])
            self.assertNotIn("magical house", fields["summary"])
            self.assertNotIn(beats[(index + 1) % 3]["action"], fields["summary"])
        self.assertNotIn("the shot cuts to", shots[1]["prompt"])
        self.assertIn("the shot cuts to", shots[2]["prompt"])
        plan = studio.sequence.build_sequence(str(self.audio_path), json.dumps({"brief": self.project["creative_brief"], "shots": shots}),
                                             json.dumps(self.project["references"]), duration_seconds=24)
        self.assertEqual(len(plan["shots"]), 3)
        self.assertEqual(plan["actual_cut_frames"], [0, 384])
        for shot in studio.sequence.compile_reviewed_shots(plan, str(self.audio_path))["shots"]:
            manifest = studio._manifest(shot["references"], True)
            if shot["boundary"] == "continue":
                manifest = "<Picture 1>: preceding retained clean frame.\n<Picture 2>: girl and bunny identity.\n<Audio 1>: approved music excerpt."
            reasons = studio.director._minimax_h3_prompt_validation_reasons(shot["prompt"], 8, user_prompt=self.project["creative_brief"],
                minimax_h3_mode="ref2va", minimax_h3_shot_count="1", reference_manifest=manifest, minimax_h3_dialogue_mode="off")
            self.assertEqual(reasons, [], shot["id"])
        with self.assertRaisesRegex(ValueError, "assigned story slots"):
            studio._chapter_shots(prompt.replace("At 00:08.000", "At 00:08.500"), 0, 576, beats)

    def test_invalid_native_timing_blocks_planning(self):
        with self.assertRaisesRegex(ValueError, "increase"):
            studio._chapter_shots(native_prompt().replace("At 00:08.000", "At 00:00.000"), 0, 384)
        with self.assertRaisesRegex(ValueError, "six-section"):
            studio._chapter_shots("A generic camera instruction", 0, 384)

    def test_final_compiler_keeps_native_contract_for_continuation_and_subject_absent_cutaway(self):
        shots = studio._chapter_shots(native_prompt(24, 3), 0, 576)
        shots[1]["boundary"] = "continue"
        fields = studio.director._minimax_h3_ref_sections(shots[2]["prompt"])
        cutaway = ("[Shot 1] An empty moonlit courtyard fills a wide composition, with pale stone arches and small windows glowing above the garden. "
                   "No people or animals are visible in this environmental cutaway. The camera tracks slowly to the right along the courtyard wall, "
                   "revealing a silver fountain and distant mountains while preserving the quiet night lighting and stable perspective. The fountain remains centered as the camera settles.")
        fields["detailed_description"] = fields["detailed_description"].split("[Shot 1]", 1)[0] + cutaway
        shots[2]["prompt"] = shots[2]["authored_prompt"] = studio.director._rebuild_minimax_h3_ref_prompt(fields)
        plan = studio.sequence.build_sequence(str(self.audio_path), json.dumps({"brief": self.project["creative_brief"], "shots": shots}),
                                             json.dumps(self.project["references"]), duration_seconds=24)
        resolved = studio.sequence.compile_reviewed_shots(plan, str(self.audio_path))
        for shot in resolved["shots"]:
            manifest = studio._manifest(shot["references"], True)
            if shot["boundary"] == "continue":
                manifest = "<Picture 1>: preceding retained clean frame.\n<Picture 2>: girl and bunny identity.\n<Audio 1>: approved music excerpt."
            reasons = studio.director._minimax_h3_prompt_validation_reasons(shot["prompt"], 8, user_prompt=self.project["creative_brief"],
                minimax_h3_mode="ref2va", reference_manifest=manifest, minimax_h3_shot_count="1", minimax_h3_dialogue_mode="off")
            self.assertEqual(reasons, [], shot["id"])
        self.assertIn("<Picture 1>: weak_reference", resolved["shots"][1]["prompt"])
        self.assertIn(cutaway, resolved["shots"][2]["prompt"])
        self.assertIn("do not request extra subjects", resolved["shots"][2]["prompt"])

    def test_native_gate_rejects_fallback_salvage_and_unapproved_packets(self):
        good = {"minimax_h3_prompt": native_prompt(), "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}
        with patch.object(studio.director, "_minimax_h3_prompt_validation_reasons", return_value=[]):
            self.assertEqual(studio._validated_chapter_prompt(good, 16, "brief", "manifest", 2, "off"), good["minimax_h3_prompt"])
            for field, value, message in (("used_template_fallback", True, "template fallback"), ("json_parse_valid", False, "strict JSON"),
                                          ("salvage_warning", "incomplete", "strict JSON"), ("ready_for_generation", False, "did not approve")):
                packet = copy.deepcopy(good)
                packet["metadata"][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    studio._validated_chapter_prompt(packet, 16, "brief", "manifest", 2, "off")

    def test_verified_words_are_sliced_exactly_and_unaligned_lyrics_are_not_timed(self):
        evidence = studio._audio_evidence(self.audio, self.audio_path, 24, 72)
        self.assertNotIn("verified_words", evidence)
        self.assertIn("never invent", evidence["lyric_timing"])
        aligned = copy.deepcopy(self.audio)
        aligned["alignment"] = {"status": "verified", "sample_rate": 48000, "events": [
            {"start_sample": 12 * 48000, "end_sample": 14 * 48000, "text": "Follow"},
            {"start_sample": 16 * 48000, "end_sample": 17 * 48000, "text": "moon"}]}
        evidence = studio._audio_evidence(aligned, self.audio_path, 24, 72)
        self.assertEqual(evidence["verified_words"], [{"start_seconds": 0.0, "end_seconds": 1.0, "text": "Follow"}])

    def test_screenplay_requires_approved_audio_before_model_dispatch(self):
        studio.audio_tools._write_json(self.audio_path, {**self.audio, "approved": False})
        with patch.object(studio, "_json_response") as backend, self.assertRaisesRegex(ValueError, "Approve"):
            studio.VideoStudioScreenplay().write(json.dumps(self.project), str(self.audio_path), str(self.output))
        backend.assert_not_called()

    def test_strict_performance_requires_alignment_before_model_dispatch(self):
        for mode in ("Lyrics + lip sync", "On-screen dialogue"):
            studio.audio_tools._write_json(self.audio_path, {**self.audio, "performance_mode": mode})
            with patch.object(studio, "_json_response") as backend, self.assertRaisesRegex(ValueError, "verified audio alignment"):
                studio.VideoStudioScreenplay().write(json.dumps(self.project), str(self.audio_path), str(self.output))
            backend.assert_not_called()

    def test_measured_energy_and_vocal_proxies_reach_director_as_advisories(self):
        report_path = self.output / "analysis.json"
        studio.audio_tools._write_json(report_path, {"suggested_excerpt": {"selected_excerpt_timeline": {"entries": [
            {"relative_start_seconds": 0, "relative_end_seconds": 2, "rms_dbfs": -18.5, "onset_density_per_second": 1.5,
             "tonal_change_proxy": 0.1, "mid_band_vocal_presence_proxy": 0.4}]}}})
        audio = {**self.audio, "analysis": {"schema": "video_studio.audio_analysis.v1", "waveform_sha256": self.audio["waveform_sha256"],
            "windows": [{"start_sample": 12 * 48000, "end_sample": 42 * 48000, "report_path": str(report_path)}]}}
        evidence = studio._audio_evidence(audio, self.audio_path, 24, 72)
        self.assertEqual(evidence["signal_spans"][0]["rms_dbfs"], -18.5)
        self.assertEqual(evidence["signal_spans"][0]["start_seconds"], 0)
        self.assertIn("not musical sections", evidence["signal_spans_note"])

    def test_invalid_live_packet_saves_bounded_diagnostic_without_accepting_a_chapter(self):
        arc = story_plan()
        bad = {"minimax_h3_prompt": "wrong format", "metadata": {"ready_for_generation": False, "json_parse_valid": True, "used_template_fallback": False}}
        with patch.object(studio, "_json_response", return_value=arc), patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", return_value=(json.dumps(bad), "", "raw" * 20000)):
            with self.assertRaisesRegex(ValueError, "Diagnostic saved"):
                studio.VideoStudioScreenplay().write(json.dumps(self.project), str(self.audio_path), str(self.output))
        failure = next(self.output.rglob("failed_chapter_0001.json"))
        report = json.loads(failure.read_text())
        self.assertEqual(report["native_prompt"], "wrong format")
        self.assertEqual(len(report["raw_response"]), 24000)
        self.assertFalse(list(self.output.rglob("chapter_0001.json")))
        self.assertFalse(list(self.output.rglob("screenplay.json")))

    def test_long_screenplay_reuses_completed_chapters_after_restart(self):
        arc = story_plan()
        calls = []
        def generate(runtime, context, target, *args, **kwargs):
            calls.append({"prompt": context.user_prompt, "audio": json.loads(kwargs["measured_audio_report_json"]), "guard": kwargs["grounding_guard_mode"],
                          "thinking": args[3], "seed": studio.torch.initial_seed(), "random": studio.torch.rand(1).item()})
            return (json.dumps({"minimax_h3_prompt": native_prompt(target.target_duration_seconds, int(target.minimax_h3_shot_count)),
                                "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}),)
        random_state = studio.torch.get_rng_state().clone()
        with patch.object(studio, "_json_response", return_value=arc) as backend, patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", side_effect=generate), patch.object(studio.director, "_minimax_h3_prompt_validation_reasons", return_value=[]):
            path, treatment_json = studio.VideoStudioScreenplay().write(json.dumps(self.project), str(self.audio_path), str(self.output))["result"]
            treatment = json.loads(treatment_json)
            self.assertEqual(len(calls), 3)
            self.assertTrue(studio.torch.equal(random_state, studio.torch.get_rng_state()))
            self.assertEqual([call["seed"] for call in calls], [17, 18, 19])
            self.assertTrue(all(call["guard"] == "off" and call["thinking"] == "off" for call in calls))
            self.assertTrue(all("Shot 1 opens without a timestamp" in call["prompt"] for call in calls))
            self.assertEqual(treatment["shots"][0]["start_frame"], 0)
            self.assertEqual(treatment["shots"][-1]["end_frame"], 65 * 24)
            self.assertIn("door", calls[1]["prompt"])
            self.assertEqual(calls[1]["audio"]["waveform_sha256"], self.audio["waveform_sha256"])
            for index, call in enumerate(calls):
                allotted = [beat for beat in arc["beats"] if beat["chapter"] == index + 1]
                other = [beat for beat in arc["beats"] if beat["chapter"] != index + 1]
                self.assertTrue(all(beat["action"] in call["prompt"] for beat in allotted))
                active_prompt = call["prompt"].split("\nNext-action context FOR FRAMING ONLY:", 1)[0]
                self.assertTrue(all(beat["action"] not in active_prompt for beat in other))
                framing = json.loads(call["prompt"].split("\nNext-action context FOR FRAMING ONLY:", 1)[1])
                if index < 2:
                    self.assertEqual(framing[-1]["next_action"], arc["beats"][(index + 1) * 3]["action"])
                self.assertIn("never perform that later action early", call["prompt"])
                self.assertIn("source and concrete traits", call["prompt"])
                self.assertNotIn("Shared story arc", call["prompt"])
                self.assertNotIn(self.audio["lyrics"], call["prompt"])
            self.assertEqual([shot["boundary"] for shot in treatment["shots"]], ["cut"] + ["continue"] * 8)
            self.assertTrue(all(shot["references"][0]["picture"] == 1 for shot in treatment["shots"]))
            Path(path).unlink()
            chapter_path = Path(treatment["director"]["chapters"][1]["path"])
            chapter_path.write_text("corrupt", encoding="utf-8")
            restored = studio.VideoStudioScreenplay().write(json.dumps(self.project), str(self.audio_path), str(self.output))["result"]
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[3]["random"], calls[1]["random"])
            self.assertEqual(backend.call_count, 1)
            self.assertEqual(backend.call_args.args[-1].name, "failed_arc.json")
            skeleton = json.loads(backend.call_args.args[1].split("\nRequired JSON shape:\n", 1)[1])
            self.assertEqual([beat["id"] for beat in skeleton["beats"]], [beat["id"] for beat in arc["beats"]])
            self.assertEqual([beat["boundary"] for beat in skeleton["beats"]], ["cut"] + ["continue"] * 8)
            self.assertEqual(json.loads(restored[1])["shots"], treatment["shots"])
        self.assertEqual(json.loads(self.audio_path.read_text()), self.audio)

    def test_new_director_contract_does_not_reuse_old_screenplay_checkpoint(self):
        project = {**self.project, "duration_seconds": 8}
        packet = {"minimax_h3_prompt": native_prompt(8, 1), "metadata": {"ready_for_generation": True, "used_template_fallback": False, "json_parse_valid": True}}
        with patch.object(studio, "_json_response", return_value=story_plan(192)) as outline, patch.object(studio.director.DiffusionGemmaCoTGenerator, "generate", return_value=(json.dumps(packet),)) as writer:
            with patch.object(studio, "_runtime_identity", return_value={"director_contract": "before-quality-contract"}):
                old = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"][0]
            old_bytes = Path(old).read_bytes()
            with patch.object(studio, "_runtime_identity", return_value={"director_contract": "quality-contract"}):
                new = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"][0]
                reused = studio.VideoStudioScreenplay().write(json.dumps(project), str(self.audio_path), str(self.output))["result"][0]
        self.assertNotEqual(old, new)
        self.assertEqual(new, reused)
        self.assertEqual(outline.call_count, 2)
        self.assertEqual(writer.call_count, 2)
        self.assertEqual(Path(old).read_bytes(), old_bytes)
        self.assertFalse(json.loads(Path(new).read_text())["approved"])
        self.assertEqual(json.loads(self.audio_path.read_text()), self.audio)


if __name__ == "__main__":
    unittest.main()
