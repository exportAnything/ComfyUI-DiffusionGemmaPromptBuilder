from __future__ import annotations

import copy
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
spec = importlib.util.spec_from_file_location("music_director_fixture", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
music = importlib.import_module(spec.name + ".music_director")


def request(operation="generate", mode="Vocal", preference="manual", cover_engine="ace15"):
    source = None if operation == "generate" else {"sha256": "a" * 64, "duration_seconds": 30, "sample_count": 1440000, "sample_rate": 48000}
    return {"settings": {"prompt": "  Warm pop for a hopeful reunion.\nKeep it intimate.", "lyrics": "", "operation": operation,
                "bpm": 104, "key": "C major", "meter": "4", "language": "en", "content_mode": mode, "duration_seconds": 30,
                "seed": 17, "cover_engine": cover_engine, "extend_before_seconds": 1.1, "extend_after_seconds": 6.1, "edit_start_seconds": 5.017, "edit_end_seconds": 10.013},
            "source": source, "preferences": {"musical_settings": preference}, "previous_plan": None, "revision_notes": ""}


def response(value):
    _, _, _, ranges = music._request(json.dumps(value), "{}")
    return {"summary": "A compact hopeful pop refrain with an intimate vocal.", "keep": ["The intimate feel."],
            "change": ["Lift the refrain with light percussion."],
            "sections": [{"start_seconds": start, "end_seconds": end, "direction": "Warm piano supports a short rising melody."} for start, end in ranges],
            "prompt": "Warm intimate pop, soft piano, gentle percussion, a hopeful rising vocal melody.",
            "settings": {key: value["settings"][key] for key in music.SETTING_KEYS},
            "limitations": [] if value["preferences"]["musical_settings"] == "manual" else ["Tempo, key and meter are proposed choices; exact source values are unmeasured."],
            "questions": [], "lyric_change_request": ""}


class MusicDirectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "output"
        self.output.mkdir()
        self.runtime = music.studio.director.RuntimeConfig("local/fixture", "transformers_inprocess", "auto", "none", True, "unload_after_run", 20)
        for item in (patch.object(music.studio.audio_tools.folder_paths, "get_output_directory", return_value=str(self.output)),
                     patch.object(music.studio, "_runtime", return_value=self.runtime),
                     patch.object(music.studio, "_runtime_identity", return_value={"model": "fixture"}),
                     patch.object(music.studio.director, "_maybe_unload")):
            item.start()
            self.addCleanup(item.stop)

    def run_plan(self, value, answers, analysis=None):
        with patch.object(music.studio.director, "_run_backend_detailed", side_effect=[SimpleNamespace(decoded_text=text) for text in answers]) as backend:
            result = music.StagecraftMusicDirectorPlan().plan(json.dumps(value), str(self.output / "job"), json.dumps(analysis or {}))
        return json.loads(result["result"][1]), backend, result

    def test_registered_output_node_and_plain_lyrics_are_serialized_without_json_escapes(self):
        value = request()
        lyrics = "[Refrain]\nYou bring me home\\Every day\nL'été returns with you."
        plan, backend, result = self.run_plan(value, [json.dumps(response(value)), lyrics])
        self.assertIs(package.NODE_CLASS_MAPPINGS["StagecraftMusicDirectorPlan"], music.StagecraftMusicDirectorPlan)
        self.assertTrue(music.StagecraftMusicDirectorPlan.OUTPUT_NODE)
        self.assertEqual(plan["lyrics"], lyrics)
        self.assertEqual(plan["user_brief"], value["settings"]["prompt"])
        self.assertEqual(plan["schema"], music.SCHEMA)
        self.assertEqual(plan["operation"], "generate")
        self.assertNotIn("lyric_change_request", plan)
        self.assertEqual(json.loads(Path(result["result"][0]).read_text(encoding="utf-8")), plan)
        self.assertEqual(result["ui"]["music_plan"][0]["plan_path"], result["result"][0])
        self.assertIsNone(backend.call_args_list[0].args[2].images)
        self.assertEqual(backend.call_args_list[0].args[0].unload_policy, "keep_loaded")
        self.assertEqual(self.runtime.unload_policy, "unload_after_run")
        with patch.object(music.studio.director, "_run_backend_detailed") as cached_backend:
            cached = music.StagecraftMusicDirectorPlan().plan(json.dumps(value), str(self.output / "job"))
        self.assertEqual(cached["result"], result["result"])
        cached_backend.assert_not_called()

    def test_empty_vocal_edit_lyrics_remain_empty_and_source_observations_reach_plan(self):
        value = request("cover", preference="source")
        analysis = {"schema": "stagecraft.music_analysis.v1", "source_sha256": "a" * 64,
                    "summary": "A quiet piano-led song, possibly around 100 BPM.", "uncertainties": ["Tempo is a listening estimate."]}
        proposed = response(value)
        proposed["settings"]["bpm"] = 100
        proposed["limitations"] = ["Tempo is a listening estimate."]
        plan, backend, _ = self.run_plan(value, [json.dumps(proposed)], analysis)
        self.assertEqual(plan["lyrics"], "")
        self.assertEqual(plan["source_analysis"], analysis)
        self.assertEqual(plan["settings"]["bpm"], 100)
        self.assertEqual(backend.call_count, 1)
        self.assertIn(analysis["summary"], backend.call_args.args[1])
        self.assertIn("not measurements", backend.call_args.args[1])

    def test_yue2_vocal_cover_writes_new_lyrics_when_none_are_supplied(self):
        value = request("cover", preference="source", cover_engine="yue2")
        proposed = response(value)
        proposed["settings"]["bpm"] = 100
        proposed["limitations"] = ["Tempo, key and meter are listening estimates."]
        lyrics = "[Verse]\nA different road opens tonight."
        plan, backend, _ = self.run_plan(value, [json.dumps(proposed), lyrics], {"source_sha256": "a" * 64, "summary": "A piano-led song."})
        self.assertEqual(plan["lyrics"], lyrics)
        self.assertEqual(backend.call_count, 2)
        self.assertIn("write complete new lyrics", backend.call_args.args[1])
        self.assertIn("do not transcribe", backend.call_args.args[1])

    def test_yue2_vocal_cover_uses_transcribed_source_lyrics_before_writing_new_ones(self):
        value = request("cover", preference="source", cover_engine="yue2")
        proposed = response(value)
        proposed["settings"]["bpm"] = 100
        proposed["limitations"] = ["Tempo, key and meter are listening estimates."]
        heard = "[Verse]\nThe words Music Flamingo heard."
        analysis = {"source_sha256": "a" * 64, "summary": "A piano-led song.",
                    "lyrics_transcription": {"text": heard, "method": "music_flamingo", "review_required": True}}
        plan, backend, _ = self.run_plan(value, [json.dumps(proposed)], analysis)
        self.assertEqual(plan["lyrics"], heard)
        self.assertEqual(backend.call_count, 1)

    def test_supplied_lyrics_are_preserved_character_for_character(self):
        value = request()
        value["settings"]["lyrics"] = " [Verse]\r\nL'été\tarrive\\Ensemble\n "
        plan, backend, _ = self.run_plan(value, [json.dumps(response(value))])
        self.assertEqual(plan["lyrics"], value["settings"]["lyrics"])
        self.assertEqual(backend.call_count, 1)

    def test_user_listening_corrections_survive_revision_without_replacing_model_observations(self):
        value = request("cover", preference="source")
        original_analysis = {"source_sha256": "a" * 64, "summary": "A piano-led song, perhaps in a major key.",
                             "observations": [{"scope": "whole_song", "description": "A piano-led song."}], "user_corrections": "Earlier correction."}
        correction = "The main instrument is a nylon-string guitar, and the song is in D minor."
        value["previous_plan"] = {"schema": music.SCHEMA, "lyrics": "", "source_analysis": {
            "summary": "This previous summary must not replace the original evidence.", "user_corrections": correction}}
        value["revision_notes"] = "Use my listening correction and keep the guitar."
        plan, backend, _ = self.run_plan(value, [json.dumps(response(value))], original_analysis)
        self.assertEqual(plan["source_analysis"]["summary"], original_analysis["summary"])
        self.assertEqual(plan["source_analysis"]["observations"], original_analysis["observations"])
        self.assertEqual(plan["source_analysis"]["user_corrections"], correction)
        self.assertEqual(original_analysis["user_corrections"], "Earlier correction.")
        self.assertIn(correction, backend.call_args.args[1])
        self.assertIn("take priority over model interpretations", backend.call_args.args[1])
        self.assertIn("never present corrections as something the listening model heard", backend.call_args.args[1])

    def test_user_can_clear_a_previous_listening_correction(self):
        value = request("cover")
        value["previous_plan"] = {"schema": music.SCHEMA, "source_analysis": {"user_corrections": ""}}
        supplied = {"source_sha256": "a" * 64, "summary": "A quiet song.", "user_corrections": "Old correction."}
        _, effective, _, _ = music._request(json.dumps(value), json.dumps(supplied))
        self.assertEqual(effective["user_corrections"], "")
        self.assertEqual(effective["summary"], supplied["summary"])

    def test_revision_keeps_original_brief_and_previous_lyrics_without_implicit_rewrite(self):
        value = request()
        value["previous_plan"] = {"schema": music.SCHEMA, "lyrics": "[Refrain]\nYou bring me home.", "prompt": "Quiet piano pop."}
        value["revision_notes"] = "Make the bass warmer and the singer more confident."
        plan, backend, _ = self.run_plan(value, [json.dumps(response(value))])
        self.assertEqual(plan["user_brief"], value["settings"]["prompt"])
        self.assertEqual(plan["lyrics"], value["previous_plan"]["lyrics"])
        self.assertIn(value["revision_notes"], backend.call_args.args[1])

    def test_explicit_lyric_replacement_uses_plain_text_for_only_the_selected_passage(self):
        value = request("replace")
        value["settings"]["lyrics"] = "[Verse]\nOriginal words."
        value["revision_notes"] = "Replace the lyrics with a short hopeful line."
        proposed = response(value)
        proposed["lyric_change_request"] = value["revision_notes"]
        plan, backend, _ = self.run_plan(value, [json.dumps(proposed), "[Verse]\nWe are coming home."])
        self.assertEqual(plan["lyrics"], "[Verse]\nWe are coming home.")
        self.assertIn("4.996 seconds", backend.call_args.args[1])
        self.assertIn("at most 12 words", backend.call_args.args[1])

    def test_invented_lyric_rewrite_authorization_is_rejected(self):
        value = request("cover")
        proposed = response(value)
        proposed["lyric_change_request"] = "Write entirely new lyrics."
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        with self.assertRaisesRegex(ValueError, "exact request"):
            music._plan(proposed, value, duration, ranges)

    def test_revising_instrumentation_does_not_reauthorize_original_lyric_request(self):
        value = request()
        value["settings"]["prompt"] = "Write hopeful lyrics for a reunion."
        value["previous_plan"] = {"schema": music.SCHEMA, "lyrics": "You bring me home."}
        value["revision_notes"] = "Use acoustic piano instead of synths."
        proposed = response(value)
        proposed["lyric_change_request"] = "Write hopeful lyrics"
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        with self.assertRaisesRegex(ValueError, "exact request"):
            music._plan(proposed, value, duration, ranges)

    def test_manual_settings_cannot_be_changed_by_model(self):
        value = request()
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        for key, item in (("bpm", 120), ("key", "D minor"), ("meter", "3"), ("language", "es"), ("content_mode", "Instrumental")):
            with self.subTest(key=key):
                proposed = response(value)
                proposed["settings"][key] = item
                with self.assertRaisesRegex(ValueError, "locked"):
                    music._plan(proposed, value, duration, ranges)

    def test_director_can_choose_supported_musical_values(self):
        value = request(preference="director")
        proposed = response(value)
        proposed["settings"].update(bpm=96, key="D minor", meter="3")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        self.assertEqual(music._plan(proposed, value, duration, ranges)["settings"]["key"], "D minor")
        for key, item in (("bpm", float("nan")), ("bpm", True), ("bpm", 104.5), ("key", "H major"), ("language", "english"), ("meter", "7")):
            with self.subTest(key=key, item=item):
                invalid = copy.deepcopy(proposed)
                invalid["settings"][key] = item
                with self.assertRaises(ValueError):
                    music._plan(invalid, value, duration, ranges)

    def test_nonmanual_prompt_omits_form_defaults_but_retains_reviewed_choices_and_lyrics(self):
        for preference in ("source", "director"):
            with self.subTest(preference=preference):
                value = request("cover", preference=preference)
                value["settings"].update(bpm=137, key="F# minor", meter="6", lyrics="[Verse]\nExact supplied words")
                value["previous_plan"] = {"schema": music.SCHEMA, "settings": {
                    "bpm": 96, "key": "D minor", "meter": "3", "language": "en", "content_mode": "Vocal"}}
                _, _, duration, ranges = music._request(json.dumps(value), "{}")
                prompt = music._plan_prompt(value, {}, duration, ranges)
                self.assertNotIn('"bpm":137', prompt)
                self.assertNotIn("F# minor", prompt)
                self.assertNotIn('"meter":"6"', prompt)
                self.assertIn("<integer from 30 to 300>", prompt)
                self.assertIn('"bpm":96', prompt)
                self.assertIn("D minor", prompt)
                self.assertIn("Exact supplied words", prompt)
                self.assertIn('"content_mode":"Vocal"', prompt)
                self.assertIn("Preserve the previous reviewed plan's musical choices", prompt)
                self.assertIn("limitations", prompt)
        value["preferences"]["musical_settings"] = "manual"
        prompt = music._plan_prompt(value, {}, duration, ranges)
        self.assertIn('"bpm":137', prompt)
        self.assertIn("F# minor", prompt)
        self.assertIn("Locked manual musical settings", prompt)
        self.assertNotIn("<integer from 30 to 300>", prompt)

    def test_generated_edits_require_concrete_keep_change_and_nonmanual_setting_notes(self):
        for operation in ("cover", "replace", "extend"):
            for preference in ("source", "director", "manual"):
                value = request(operation, preference=preference)
                _, _, duration, ranges = music._request(json.dumps(value), "{}")
                for field in ("keep", "change", "limitations"):
                    if field == "limitations" and preference == "manual":
                        continue
                    with self.subTest(operation=operation, preference=preference, field=field):
                        proposed = response(value)
                        proposed[field] = []
                        with self.assertRaisesRegex(ValueError, field.capitalize() if field != "limitations" else "estimated or proposed"):
                            music._plan(proposed, value, duration, ranges)
        value = request(preference="director")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        proposed = response(value)
        proposed["keep"] = []
        self.assertEqual(music._plan(proposed, value, duration, ranges)["keep"], [])

    def test_empty_review_fields_trigger_existing_repair_without_fabricated_notes(self):
        value = request("cover", preference="source")
        proposed = response(value)
        invalid = {**proposed, "keep": [], "change": [], "limitations": []}
        plan, backend, _ = self.run_plan(value, [json.dumps(invalid), json.dumps(proposed)])
        self.assertEqual(backend.call_count, 2)
        self.assertIn("needs correction", backend.call_args_list[1].args[1])
        self.assertEqual(plan["keep"], proposed["keep"])
        self.assertEqual(plan["change"], proposed["change"])
        self.assertEqual(plan["limitations"], proposed["limitations"])
        self.assertEqual(plan["lyrics"], "")

    def test_missing_setting_uncertainty_after_repair_fails_without_saved_plan(self):
        value = request("cover", preference="source")
        invalid = response(value)
        invalid["limitations"] = []
        with self.assertRaisesRegex(ValueError, "estimated or proposed"):
            self.run_plan(value, [json.dumps(invalid), json.dumps(invalid)])
        self.assertEqual(list((self.output / "job").rglob("*.json")), list((self.output / "job").rglob("*.failure.json")))

    def test_prompt_ends_with_ordered_complete_template_and_explicit_types(self):
        value = request("cover", preference="source")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        prompt = music._plan_prompt(value, {"summary": "Source evidence appears before the output contract."}, duration, ranges)
        template = json.loads(prompt.rsplit("extra text:\n", 1)[1])
        self.assertEqual(list(template)[:2], ["summary", "prompt"])
        self.assertEqual(set(template), set(response(value)))
        self.assertIn("prompt: REQUIRED separate field", prompt)
        self.assertIn("bpm is a JSON integer, not a quoted number", prompt)
        self.assertIn("A mode alone is not a key", prompt)
        self.assertLess(prompt.index("Source evidence appears"), prompt.index("Required output fields:"))
        with self.assertRaisesRegex(ValueError, "concise summary"):
            music._plan(template, value, duration, ranges)

    def test_missing_prompt_and_unfilled_placeholders_remain_invalid(self):
        value = request("cover", preference="source")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        invalid = response(value)
        invalid.pop("prompt")
        with self.assertRaisesRegex(ValueError, "concise prompt"):
            music._plan(invalid, value, duration, ranges)
        for field in ("summary", "prompt", "keep", "change", "limitations"):
            proposed = response(value)
            proposed[field] = "<unfilled placeholder>" if field in ("summary", "prompt") else ["<unfilled placeholder>"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                music._plan(proposed, value, duration, ranges)

    def test_extension_duration_and_editable_ranges_use_exact_source_samples(self):
        value = request("extend")
        value["source"].update(duration_seconds=10.013, sample_count=480624)
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        self.assertEqual(duration, 826224 / 48000)
        self.assertEqual(ranges, [[0, 1.1], [11.113, 17.213]])
        proposed = response(value)
        self.assertEqual(len(music._plan(proposed, value, duration, ranges)["sections"]), 2)
        proposed["sections"] = [{"start_seconds": 1.1, "end_seconds": 11.113, "direction": "Rewrite the original middle."}]
        with self.assertRaisesRegex(ValueError, "editable time ranges"):
            music._plan(proposed, value, duration, ranges)

    def test_replacement_sections_cannot_modify_unselected_music_or_overlap(self):
        value = request("replace")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        for sections in ([{"start_seconds": 0, "end_seconds": 30, "direction": "New full song."}],
                         [{"start_seconds": 5.017, "end_seconds": 8, "direction": "First."}, {"start_seconds": 7, "end_seconds": 10.013, "direction": "Second."}]):
            proposed = response(value)
            proposed["sections"] = sections
            with self.assertRaisesRegex(ValueError, "editable time ranges"):
                music._plan(proposed, value, duration, ranges)

    def test_source_mismatch_and_invalid_input_fail_before_backend(self):
        value = request("cover")
        with patch.object(music.studio.director, "_run_backend_detailed") as backend:
            with self.assertRaisesRegex(ValueError, "different audio"):
                music.StagecraftMusicDirectorPlan().plan(json.dumps(value), str(self.output), json.dumps({"source_sha256": "b" * 64}))
        backend.assert_not_called()
        for change in ({"source": None}, {"preferences": {"musical_settings": "automatic"}}, {"revision_notes": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                music._request(json.dumps({**value, **change}), "{}")

    def test_instrumental_needs_no_lyrics_call(self):
        value = request(mode="Instrumental")
        plan, backend, _ = self.run_plan(value, [json.dumps(response(value))])
        self.assertEqual(plan["lyrics"], "")
        self.assertEqual(backend.call_count, 1)

    def test_invalid_plan_json_receives_one_repair_then_lyrics_stay_plain_text(self):
        value = request()
        plan, backend, _ = self.run_plan(value, ['{"summary":"bad\\Escape"}', json.dumps(response(value)), "[Refrain]\nHome with you."])
        self.assertEqual(backend.call_count, 3)
        self.assertEqual(plan["lyrics"], "[Refrain]\nHome with you.")
        self.assertIn("needs correction", backend.call_args_list[1].args[1])

    def test_short_song_rejects_full_song_lyric_length_then_accepts_compact_retry(self):
        value = request()
        plan, backend, _ = self.run_plan(value, [json.dumps(response(value)), "word " * 100, "[Refrain]\nWe find our way home."])
        self.assertEqual(backend.call_count, 3)
        self.assertEqual(plan["lyrics"], "[Refrain]\nWe find our way home.")
        self.assertIn("at most 75 words", backend.call_args.args[1])

    def test_prompt_has_music_task_boundaries_and_no_required_video_concept(self):
        value = request("extend", preference="source")
        _, _, duration, ranges = music._request(json.dumps(value), "{}")
        prompt = music._plan_prompt(value, {}, duration, ranges)
        self.assertNotIn("image-grounded music-video Director", prompt)
        self.assertNotIn("music/video relationship", prompt)
        self.assertIn("continue the source naturally", prompt)
        self.assertIn("isolated-stem editing", prompt)
        self.assertIn("does not guarantee the identical singer", prompt)

    def test_output_cannot_escape_comfy_output_directory(self):
        value = request()
        with self.assertRaisesRegex(ValueError, "inside ComfyUI output"):
            music.StagecraftMusicDirectorPlan().plan(json.dumps(value), str(self.output.parent / "elsewhere"))

    def test_cancellation_during_final_call_unloads_and_does_not_save_plan(self):
        for mode in ("Instrumental", "Vocal"):
            with self.subTest(mode=mode):
                value = request(mode=mode)
                cancelled = False
                answers = [json.dumps(response(value))] + (["[Refrain]\nYou bring me home."] if mode == "Vocal" else [])

                def backend(*args):
                    nonlocal cancelled
                    answer = answers.pop(0)
                    cancelled = not answers
                    return SimpleNamespace(decoded_text=answer)

                def check_interrupt():
                    if cancelled:
                        raise music.studio.sequence.mm.InterruptProcessingException()

                with patch.object(music.studio.director, "_run_backend_detailed", side_effect=backend), \
                     patch.object(music.studio.sequence.mm, "throw_exception_if_processing_interrupted", side_effect=check_interrupt):
                    with self.assertRaises(music.studio.sequence.mm.InterruptProcessingException):
                        music.StagecraftMusicDirectorPlan().plan(json.dumps(value), str(self.output / mode))
                self.assertEqual(list((self.output / mode).rglob("*.json")), [])
                music.studio.director._maybe_unload.assert_any_call(self.runtime)


if __name__ == "__main__":
    unittest.main()
