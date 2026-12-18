from __future__ import annotations

import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_studio_audio as studio

_SPLATSTAGE_ROOT = Path(__file__).resolve().parents[2] / "ComfyUI-SplatStage"
if _SPLATSTAGE_ROOT.is_dir():
    sys.path.append(str(_SPLATSTAGE_ROOT))
try:
    from four_d_splat.core import splatstage_audio_envelope
    from four_d_splat.splatstage_timeline import analyze_splatstage_audio
except ImportError:
    # The SplatStage nodes ship as a separate package beside this one, so an
    # install or checkout without them cannot exercise this integration. The
    # module skips instead of erroring, which keeps the failure honest about
    # being a missing optional neighbour rather than a broken node.
    raise unittest.SkipTest("ComfyUI-SplatStage is not installed beside this package") from None


class _TimelineNode:
    pass


def tone(seconds=6.0, rate=48000, frequency=440.0):
    time = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    wave = (0.12 * torch.sin(2 * torch.pi * frequency * time)).reshape(1, 1, -1)
    return {"waveform": wave.repeat(1, 2, 1), "sample_rate": rate}


class VideoStudioAudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "input"
        self.output = self.root / "output"
        self.input.mkdir()
        self.output.mkdir()
        real_native = studio._native
        def native(name, **inputs):
            if name == "SplatStageAudioEnvelope":
                return splatstage_audio_envelope(**inputs)
            return real_native(name, **inputs)
        self.patches = [patch.object(studio.folder_paths, "get_input_directory", return_value=str(self.input)),
                        patch.object(studio.folder_paths, "get_output_directory", return_value=str(self.output)),
                        patch.object(studio, "_native", side_effect=native)]
        self.had_registry = "nodes" in sys.modules
        self.original_registry = sys.modules.get("nodes")
        sys.modules["nodes"] = SimpleNamespace(NODE_CLASS_MAPPINGS={"SplatStageTimelineDirector": _TimelineNode})
        for item in self.patches:
            item.start()

    def tearDown(self):
        if self.had_registry:
            sys.modules["nodes"] = self.original_registry
        else:
            sys.modules.pop("nodes", None)
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def audition(self, node=None, **kwargs):
        values = dict(source_mode="Upload/reuse", brief="A complete instrumental", lyrics="", content_mode="Instrumental",
                      song_seconds=180, candidate_count=2, seed=4, bpm=120, key="C major", meter="4", language="en",
                      source_path=str(self.input / "source.wav"), regenerate=False)
        values.update(kwargs)
        result = (node or studio.DiffusionGemmaVideoStudioACE15Song()).audition(**values)
        return result["result"][0]

    def prepare(self, audition, **kwargs):
        values = dict(audition_descriptor_path=audition, candidate_index=1, excerpt_start_seconds=1.0,
                      video_frames=72, fps=24, performance_mode="Natural", approved=False)
        values.update(kwargs)
        result = studio.DiffusionGemmaVideoStudioSoundtrack().prepare(**values)
        return studio._read_json(result["result"][0])

    def test_float_wav_round_trip_preserves_waveform_hash(self):
        source = tone()
        path = studio._write_audio(self.input / "source.wav", source)
        self.assertEqual(studio.audio_tools.waveform_sha256(source), studio.audio_tools.waveform_sha256(studio._read_audio(path)))

    def test_upload_and_reuse_do_not_access_generation_or_model_files(self):
        studio._write_audio(self.input / "source.wav", tone(rate=32000))
        with patch.object(studio, "_generate", side_effect=AssertionError("GPU generator executed")), patch.object(
            studio, "_model_signature", side_effect=AssertionError("Model files validated")
        ):
            path = self.audition()
            saved = studio._read_json(path)
            again = self.audition(studio.DiffusionGemmaVideoStudioMusic3Song(), source_path=path)
        self.assertEqual(path, again)
        self.assertEqual(saved["engine"], "upload")
        self.assertEqual(len(saved["candidates"]), 1)
        self.assertEqual(saved["candidates"][0]["sample_rate"], 48000)
        self.assertAlmostEqual(saved["candidates"][0]["loudness"]["measured_lufs"], -14, delta=1)

    def test_uploaded_song_retains_language_and_meter_for_optional_analysis(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        lyrics = "[Verse]\nBonjour mon ami"
        audition = self.audition(lyrics=lyrics, content_mode="Vocal", bpm=99, key="F minor", meter="3", language="fr")
        manifest = studio._read_json(audition)
        self.assertEqual({key: manifest["request"][key] for key in ("bpm", "key", "meter", "language")},
                         {"bpm": 99, "key": "F minor", "meter": "3", "language": "fr"})
        alignment = studio._write_json(self.input / "alignment.json", {"sample_rate": 48000,
            "mode": "Lyrics + lip sync", "status": "aligned",
            "waveform_sha256": manifest["candidates"][0]["waveform_sha256"],
            "lyrics_sha256": studio.hashlib.sha256(lyrics.encode("utf-8")).hexdigest(),
            "events": [{"start_sample": 52800, "end_sample": 96000, "text": "Bonjour mon ami", "confidence": 1.0}]})
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_auto_alignment", return_value=alignment) as align, patch.object(studio, "_analyze", return_value={}) as analyze:
            self.prepare(audition, performance_mode="Lyrics + lip sync", vocal_stem_path=source, alignment_mode="Auto local alignment")
        self.assertEqual(align.call_args.kwargs["language"], "fr")
        self.assertEqual(analyze.call_args.args[-2:], (99.0, 3))

    def test_two_candidates_cache_and_extend_without_reexecuting_first(self):
        with patch.object(studio, "_generate", return_value=(tone(), {"diffusion": 0.25})) as generate, patch.object(
            studio, "_model_signature", return_value=[]
        ):
            first = self.audition(source_mode="Generate", candidate_count=1)
            second = self.audition(source_mode="Generate", candidate_count=2)
            third = self.audition(source_mode="Generate", candidate_count=2)
        self.assertEqual(generate.call_count, 2)
        a = studio._read_json(first)["candidates"]
        b = studio._read_json(second)["candidates"]
        self.assertEqual(a[0]["master_path"], b[0]["master_path"])
        self.assertEqual(second, third)
        self.assertEqual([c["seed"] for c in b], [4, 1013])

    def test_exact_excerpt_mastering_and_approval_cache(self):
        studio._write_audio(self.input / "source.wav", tone())
        audition = self.audition()
        prepared = self.prepare(audition)
        self.assertFalse(prepared["approved"])
        self.assertEqual(prepared["excerpt_start_sample"], 48000)
        self.assertEqual(prepared["excerpt_end_sample"], 192000)
        self.assertEqual(prepared["guide_sample_count"], 288000)
        self.assertEqual(prepared["delivery_sample_count"], 144000)
        self.assertLessEqual(prepared["loudness"]["measured_dbtp"], -0.85)
        with patch.object(studio, "_analyze", wraps=studio._analyze) as analysis:
            approved = self.prepare(audition, approved=True)
        self.assertTrue(approved["approved"])
        self.assertEqual(prepared["waveform_sha256"], approved["waveform_sha256"])
        self.assertEqual(prepared["delivery_file_sha256"], approved["delivery_file_sha256"])
        self.assertEqual(analysis.call_count, 0)

    def test_ducking_attack_and_release_change_delivery_and_preserve_guide(self):
        studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "voice.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        fast = self.prepare(audition, voice_over_path=voice, voice_over_start_seconds=0.5,
                            ducking_attack_ms=1.0, ducking_release_ms=20.0)
        slow = self.prepare(audition, voice_over_path=voice, voice_over_start_seconds=0.5,
                            ducking_attack_ms=600.0, ducking_release_ms=800.0)
        self.assertEqual(fast["guide_waveform_sha256"], slow["guide_waveform_sha256"])
        self.assertNotEqual(fast["delivery_waveform_sha256"], slow["delivery_waveform_sha256"])
        self.assertEqual(slow["ducking"], {"depth_db": -9.0, "attack_ms": 600.0, "release_ms": 800.0})
        self.assertEqual(slow["settings"]["ducking_attack_ms"], 600.0)
        fast_mix = studio._read_audio(Path(fast["delivery_path"]).parent / "premaster.wav")["waveform"]
        slow_mix = studio._read_audio(Path(slow["delivery_path"]).parent / "premaster.wav")["waveform"]
        self.assertGreater(float((fast_mix - slow_mix).abs().max()), 0.001)
        with self.assertRaisesRegex(ValueError, "ducking attack"):
            self.prepare(audition, ducking_attack_ms=0.0)

    def test_reviewed_delivery_hash_blocks_changed_voice_at_same_path(self):
        studio._write_audio(self.input / "source.wav", tone())
        voice_path = self.input / "voice.wav"
        voice = studio._write_audio(voice_path, tone(seconds=1, frequency=170))
        audition = self.audition()
        preview = self.prepare(audition, voice_over_path=voice)
        approved = self.prepare(audition, voice_over_path=voice, approved=True,
                                reviewed_delivery_sha256=preview["delivery_file_sha256"])
        self.assertTrue(approved["approved"])
        self.assertEqual(approved["reviewed_delivery_sha256"], preview["delivery_file_sha256"])
        studio._write_audio(voice_path, tone(seconds=1, frequency=330))
        with self.assertRaisesRegex(ValueError, "mix changed since review"):
            self.prepare(audition, voice_over_path=voice, approved=True,
                         reviewed_delivery_sha256=preview["delivery_file_sha256"])
        revised = self.prepare(audition, voice_over_path=voice)
        self.assertFalse(revised["approved"])
        self.assertNotEqual(revised["delivery_file_sha256"], preview["delivery_file_sha256"])
        with self.assertRaisesRegex(ValueError, "mix changed since review"):
            self.prepare(audition, voice_over_path=voice, approved=True,
                         reviewed_delivery_sha256=preview["delivery_file_sha256"])

    def test_legacy_peak_repair_clears_review_binding_and_remains_reviewable(self):
        studio._write_audio(self.input / "source.wav", tone())
        audition = self.audition()
        saved = self.prepare(audition, approved=True)
        path = Path(saved["delivery_path"])
        legacy = tone(seconds=3)
        legacy["waveform"] *= 8
        studio._write_audio(path, legacy)
        original_hash = studio._file_hash(path)
        info = studio._describe_audio(path)
        measurement = studio._loudness(path, -14, -1)
        saved.update(delivery_file_sha256=original_hash, delivery_waveform_sha256=info["waveform_sha256"],
                     reviewed_delivery_sha256=original_hash)
        saved["loudness"].update(after=measurement, measured_dbtp=float(measurement["input_tp"]), measured_lufs=float(measurement["input_i"]))
        studio._write_json(path.parent / "approved.json", saved)
        with self.assertRaisesRegex(ValueError, "mix changed since review"):
            self.prepare(audition, approved=True, reviewed_delivery_sha256=original_hash)
        repaired = studio._read_json(path.parent / "approved.json")
        self.assertFalse(repaired["approved"])
        self.assertEqual(repaired["reviewed_delivery_sha256"], "")
        self.assertNotEqual(repaired["delivery_file_sha256"], original_hash)
        self.assertEqual(repaired["delivery_file_sha256"], studio._file_hash(path))
        preview = self.prepare(audition)
        self.assertFalse(preview["approved"])
        self.assertLessEqual(preview["loudness"]["measured_dbtp"], -1)

    def test_short_source_and_unverified_lipsync_are_rejected(self):
        studio._write_audio(self.input / "source.wav", tone())
        audition = self.audition()
        with self.assertRaisesRegex(ValueError, "too short"):
            self.prepare(audition, video_frames=240)
        with self.assertRaisesRegex(ValueError, "intended lyrics"):
            self.prepare(audition, performance_mode="Lyrics + lip sync")
        with self.assertRaisesRegex(ValueError, "dialogue recording"):
            self.prepare(audition, performance_mode="On-screen dialogue")

    def test_voice_over_changes_delivery_without_changing_motion_guide(self):
        studio._write_audio(self.input / "source.wav", tone())
        studio._write_audio(self.input / "voice.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        clean = self.prepare(audition)
        with_voice = self.prepare(audition, voice_over_path=str(self.input / "voice.wav"), voice_over_start_seconds=0.5)
        self.assertEqual(clean["guide_waveform_sha256"], with_voice["guide_waveform_sha256"])
        self.assertNotEqual(clean["delivery_waveform_sha256"], with_voice["delivery_waveform_sha256"])
        self.assertEqual(with_voice["delivery_sample_count"], 144000)

    def test_file_mutation_and_path_escape_are_rejected(self):
        studio._write_audio(self.input / "source.wav", tone())
        audition = self.audition()
        candidate = studio._read_json(audition)["candidates"][0]
        with Path(candidate["master_path"]).open("ab") as handle:
            handle.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.prepare(audition)
        outside = self.root / "outside.wav"
        outside.write_bytes(b"outside")
        with self.assertRaisesRegex(ValueError, "inside ComfyUI"):
            studio._local_path(outside)

    def test_shared_prompts_keep_exact_lyrics_and_full_duration(self):
        lyrics = "[Verse]\nThese exact words\n[Chorus]\nRemain unchanged"
        result = studio._prompts("A warm acoustic arrangement", lyrics, "Mixed sections", 180, 105, "D minor", "4", "en")
        self.assertEqual(result["lyrics"], lyrics)
        self.assertIn("180 seconds", result["music3_caption"])
        self.assertIn("warm acoustic", result["ace_tags"])

    def test_native_engine_recipes_and_actual_music3_duration(self):
        calls = []
        def native(name, **inputs):
            calls.append((name, inputs))
            if name == "MiniMaxMusic3TextEncode":
                return (["conditioning"], 131.5)
            return ({"sentinel": name},)
        request = dict(prompts={"ace_tags": "style", "music3_caption": "caption", "lyrics": "[Chorus]\nwords"},
                       bpm=120, song_seconds=180, meter="4", language="en", key="C major")
        with patch.object(studio, "_native", side_effect=native):
            studio._generate("music3", request, 12)
        by_name = dict(calls)
        self.assertEqual(by_name["CLIPLoader"]["type"], "minimax")
        self.assertEqual(by_name["EmptyMiniMaxMusic3LatentAudio"]["seconds"], 131.5)
        self.assertEqual(by_name["KSampler"]["steps"], 30)
        calls.clear()
        with patch.object(studio, "_native", side_effect=native):
            studio._generate("ace15", request, 12)
        by_name = dict(calls)
        self.assertEqual(by_name["TextEncodeAceStepAudio1.5"]["duration"], 180)
        self.assertTrue(by_name["TextEncodeAceStepAudio1.5"]["generate_audio_codes"])
        self.assertEqual(by_name["KSampler"]["steps"], 8)
        self.assertEqual(by_name["KSampler"]["cfg"], 1)

    def test_rational_frame_clock_does_not_accumulate_rounded_frame_drift(self):
        self.assertEqual(studio._samples_for_frames(1440, 24), 2880000)
        expected = round(1001 * 48000 / 29.97)
        self.assertEqual(studio._samples_for_frames(1001, 29.97), expected)

    def test_long_upload_reads_a_bounded_window_after_the_old_600_second_limit(self):
        path = self.input / "long.wav"
        studio._ffmpeg(["-f", "lavfi", "-i", "sine=frequency=100:sample_rate=1000:duration=610",
                        "-c:a", "pcm_f32le", str(path)])
        info = studio._audio_info(path)
        window = studio._read_audio(path, 600000, 602000)
        self.assertEqual(info["sample_count"], 610000)
        self.assertEqual(window["waveform"].shape[-1], 2000)
        self.assertEqual(window["sample_rate"], 1000)

    def test_verified_dialogue_is_shifted_to_master_clock_and_changes_guide(self):
        studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "dialogue.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        alignment_path = self.input / "alignment.json"
        studio._write_json(alignment_path, {"sample_rate": 48000, "mode": "On-screen dialogue", "status": "verified",
            "waveform_sha256": studio._describe_audio(voice)["waveform_sha256"],
            "events": [{"start_sample": 0, "end_sample": 24000, "text": "A spoken line", "confidence": 0.9}]})
        clean = self.prepare(audition)
        spoken = self.prepare(audition, performance_mode="On-screen dialogue", dialogue_path=voice,
                              dialogue_start_seconds=0.5, alignment_path=str(alignment_path))
        event = spoken["alignment"]["events"][0]
        self.assertEqual(event["start_sample"], 72000)
        self.assertEqual(event["end_sample"], 96000)
        self.assertNotEqual(clean["guide_waveform_sha256"], spoken["guide_waveform_sha256"])
        self.assertEqual(spoken["performance_mode"], "On-screen dialogue")
        guide = studio._read_audio(spoken["guide_path"])["waveform"]
        self.assertEqual(float(guide[..., :72000].abs().max()), 0)
        self.assertEqual(float(guide[..., 120000:].abs().max()), 0)
        self.assertGreater(float(guide[..., 72000:120000].abs().max()), 0)

    def test_dialogue_alignment_cannot_outlast_recording_even_when_excerpt_has_room(self):
        studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "dialogue.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        for events in ([{"start_sample": 0, "end_sample": 72000, "text": "Overlong", "confidence": 1.0}],
                       [{"start_sample": 0, "end_sample": 24000, "text": "Valid", "confidence": 1.0},
                        {"start_sample": 72000, "end_sample": 96000, "text": "After recording", "confidence": 1.0}]):
            with self.subTest(events=events):
                alignment = studio._write_json(self.input / "alignment.json", {"sample_rate": 48000,
                    "mode": "On-screen dialogue", "status": "verified",
                    "waveform_sha256": studio._describe_audio(voice)["waveform_sha256"], "events": events})
                with self.assertRaisesRegex(ValueError, "beyond the supplied recording"):
                    self.prepare(audition, performance_mode="On-screen dialogue", dialogue_path=voice,
                        alignment_path=alignment)

    def test_supplied_stem_and_alignment_bypass_automatic_models(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "dialogue.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        alignment = studio._write_json(self.input / "alignment.json", {"sample_rate": 48000, "mode": "On-screen dialogue", "status": "verified",
            "waveform_sha256": studio._describe_audio(voice)["waveform_sha256"],
            "events": [{"start_sample": 0, "end_sample": 24000, "text": "A spoken line", "confidence": 0.9}]})
        with patch.object(studio, "_analysis_models", side_effect=AssertionError("Automatic model accessed")), patch.object(
            studio, "_auto_stems", side_effect=AssertionError("Separator ran")
        ), patch.object(studio, "_auto_alignment", side_effect=AssertionError("Aligner ran")):
            prepared = self.prepare(audition, performance_mode="On-screen dialogue", dialogue_path=voice,
                vocal_stem_path=source, alignment_path=alignment, separation_mode="Auto local stems", alignment_mode="Auto local alignment")
        self.assertEqual(prepared["alignment"]["events"][0]["start_sample"], 48000)
        self.assertFalse(prepared["approved"])

    def test_auto_stems_stream_exact_clock_cache_and_reject_native_fallback(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        source_hash = studio._describe_audio(source)["waveform_sha256"]
        def separate(name, **inputs):
            self.assertEqual(name, "FL_Audio_Separation")
            self.assertLessEqual(inputs["audio"]["waveform"].shape[-1], 34 * 48000)
            return tuple({"sample_rate": 48000, "waveform": tone(seconds=inputs["audio"]["waveform"].shape[-1] / 48000, frequency=170)["waveform"] * factor} for factor in (.1, .2, .3, .4))
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_native", side_effect=separate) as native:
            first = studio._auto_stems(source, source_hash)
            second = studio._auto_stems(source, source_hash)
        self.assertEqual(native.call_count, 1)
        self.assertEqual(first["stems"], second["stems"])
        self.assertEqual(first["stems"]["vocals"]["sample_count"], 288000)
        with patch.object(studio, "_analysis_models", return_value=[{"changed": True}]), patch.object(studio, "_native", side_effect=lambda name, **inputs: (inputs["audio"],) * 4):
            with self.assertRaisesRegex(ValueError, "unchanged mix"):
                studio._auto_stems(source, source_hash)
        self.assertFalse(list((self.output / "video_studio" / "audio" / "stems").rglob("*.partial.wav")))

    def test_auto_alignment_saves_uncertain_evidence_without_changing_performance_mode(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        stem = studio._write_audio(self.input / "stem.wav", tone(frequency=170))
        source_hash = studio._describe_audio(source)["waveform_sha256"]
        text = "[Verse]\nA clear sung line"
        phrase = {"text": "A clear sung line", "timestamp": (1.5, 2.0)}
        calls = []
        def transcribe(**inputs):
            calls.append(inputs)
            return {"chunks": [dict(phrase)]}
        def native(name, **inputs):
            self.assertEqual(name, "Load Whisper (mtb)")
            self.assertFalse(inputs["download_missing"])
            return ({"transcribe": transcribe},)
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_native", side_effect=native), patch.object(studio.lyric_tools, "_offload_model"):
            path = studio._auto_alignment(source, source_hash, text, "Lyrics + lip sync", 48000, 192000, stem_path=stem)
            saved = studio._read_json(path)
            self.assertEqual(saved["events"][0]["start_sample"], 72000)
            self.assertEqual(saved["waveform_sha256"], source_hash)
            self.assertEqual(saved["status"], "aligned")
            phrase["text"] = "Unrelated invented astronaut words"
            path = studio._auto_alignment(source, source_hash, text + "\nchanged", "Lyrics + lip sync", 48000, 192000, stem_path=stem)
            uncertain = studio._read_json(path)
            self.assertEqual(uncertain["mode"], "Lyrics + lip sync")
            self.assertEqual(uncertain["status"], "needs_review")
            self.assertLess(uncertain["events"][0]["confidence"], .55)
            self.assertEqual(uncertain["window_reports"][0]["observed_phrases"][0]["text"], phrase["text"])
            self.assertIn("alignment_confidence_below_threshold", uncertain["warnings"][0])
            self.assertEqual(len(calls), 2, "Candidate matching must not repeat transcription")
            self.assertEqual(studio._auto_alignment(source, source_hash, text + "\nchanged", "Lyrics + lip sync", 48000, 192000, stem_path=stem), path)
            self.assertEqual(len(calls), 2)

    def test_auto_alignment_uses_full_song_offset_and_duration(self):
        source = studio._write_audio(self.input / "source.wav", tone(seconds=18))
        stem = studio._write_audio(self.input / "stem.wav", tone(seconds=18, frequency=170))
        source_hash = studio._describe_audio(source)["waveform_sha256"]
        pipeline = {"transcribe": lambda **inputs: {"chunks": [{"text": "A clear sung line", "timestamp": (3, 3.5)}]}}
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_native", return_value=(pipeline,)), patch.object(
            studio.lyric_tools, "_align_phrases", wraps=studio.lyric_tools._align_phrases
        ) as align, patch.object(studio.lyric_tools, "_offload_model"):
            path = studio._auto_alignment(source, source_hash, "[Verse]\nA clear sung line", "Lyrics + lip sync", 12 * 48000, 15 * 48000, stem_path=stem)
        self.assertEqual(align.call_args.args[2:4], (10.0, 18.0))
        report = studio._read_json(path)
        self.assertEqual(report["events"][0]["start_sample"], 13 * 48000)
        self.assertEqual(report["events"][0]["end_sample"], round(13.5 * 48000))

    def test_strict_mix_preview_without_timing_is_playable_but_cannot_be_approved(self):
        studio._write_audio(self.input / "source.wav", tone())
        audition = self.audition(content_mode="Vocal", lyrics="[Verse]\nA clear sung line")
        with patch.object(studio, "_analyze", return_value={}):
            preview = self.prepare(audition, performance_mode="Lyrics + lip sync")
            self.assertTrue(Path(preview["delivery_path"]).is_file())
            self.assertEqual(studio._audio_info(preview["delivery_path"])["sample_count"], 144000)
            self.assertEqual(preview["performance_mode"], "Lyrics + lip sync")
            self.assertEqual(preview["alignment"]["status"], "needs_review")
            self.assertFalse(preview["approved"])
            with self.assertRaisesRegex(ValueError, "verified alignment report"):
                self.prepare(audition, performance_mode="Lyrics + lip sync", approved=True,
                             reviewed_delivery_sha256=preview["delivery_file_sha256"])
            with self.assertRaisesRegex(ValueError, "verified alignment report"):
                self.prepare(audition, performance_mode="Lyrics + lip sync", excerpt_start_seconds=0.5, approved=True)

    def test_uncertain_automatic_preview_reuses_audio_and_rejects_cached_approval(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        lyrics = "[Verse]\nA clear sung line"
        audition = self.audition(content_mode="Vocal", lyrics=lyrics)
        manifest = studio._read_json(audition)
        report = {"sample_rate": 48000, "mode": "Lyrics + lip sync", "status": "needs_review",
            "waveform_sha256": manifest["candidates"][0]["waveform_sha256"],
            "lyrics_sha256": studio.hashlib.sha256(lyrics.encode("utf-8")).hexdigest(),
            "warnings": ["alignment_confidence_below_threshold"],
            "events": [{"start_sample": 72000, "end_sample": 96000, "text": "Uncertain line", "confidence": 0.3}]}
        report_path = studio._write_json(self.input / "alignment.json", report)
        with patch.object(studio, "_analyze", return_value={}), patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_auto_alignment", return_value=report_path) as align:
            preview = self.prepare(audition, performance_mode="Lyrics + lip sync", alignment_mode="Auto local alignment", vocal_stem_path=source)
            self.assertFalse(preview["approved"])
            self.assertEqual(preview["alignment"]["status"], "needs_review")
            self.assertEqual(preview["alignment_file_sha256"], studio._file_hash(report_path))
            self.assertEqual(preview["delivery_sample_count"], 144000)
            again = self.prepare(audition, performance_mode="Lyrics + lip sync", alignment_mode="Auto local alignment", vocal_stem_path=source)
            self.assertEqual(preview["delivery_file_sha256"], again["delivery_file_sha256"])
            self.assertEqual(align.call_count, 1)
            with self.assertRaisesRegex(ValueError, "needs review"):
                self.prepare(audition, performance_mode="Lyrics + lip sync", alignment_mode="Auto local alignment", vocal_stem_path=source,
                             approved=True, reviewed_delivery_sha256=preview["delivery_file_sha256"])
            self.assertEqual(align.call_count, 1)
        self.assertFalse((Path(preview["delivery_path"]).parent / "approved.json").exists())
        with self.assertRaisesRegex(ValueError, "needs review"):
            self.prepare(audition, performance_mode="Lyrics + lip sync", alignment_path=report_path, approved=True)

    def test_unapproved_alignment_still_rejects_wrong_source_and_lyrics(self):
        base = {"sample_rate": 48000, "mode": "Lyrics + lip sync", "status": "needs_review", "events": [],
                "waveform_sha256": "a" * 64, "lyrics_sha256": "b" * 64}
        path = studio._write_json(self.input / "alignment.json", base)
        with self.assertRaisesRegex(ValueError, "different audio waveform"):
            studio._alignment(path, "Lyrics + lip sync", "c" * 64, 0, 48000, lyrics_hash="b" * 64, preview=True)
        with self.assertRaisesRegex(ValueError, "different lyrics"):
            studio._alignment(path, "Lyrics + lip sync", "a" * 64, 0, 48000, lyrics_hash="c" * 64, preview=True)

    def test_crossing_vocal_boundary_is_previewable_but_remains_unapproved(self):
        report = {"sample_rate": 48000, "mode": "Lyrics + lip sync", "status": "verified",
                  "waveform_sha256": "a" * 64, "lyrics_sha256": "b" * 64,
                  "events": [{"start_sample": 24000, "end_sample": 72000, "text": "A line", "confidence": .9}]}
        path = studio._write_json(self.input / "alignment.json", report)
        preview = studio._alignment(path, "Lyrics + lip sync", "a" * 64, 48000, 96000, lyrics_hash="b" * 64, preview=True)
        self.assertEqual(preview["status"], "needs_review")
        self.assertEqual(preview["events"], report["events"])
        with self.assertRaisesRegex(ValueError, "cuts through a vocal event"):
            studio._alignment(path, "Lyrics + lip sync", "a" * 64, 48000, 96000, lyrics_hash="b" * 64)

    def test_native_band_envelopes_are_cached_with_sample_origins(self):
        source = studio._write_audio(self.input / "source.wav", tone(frequency=100))
        report = studio._analyze(source, studio._describe_audio(source)["waveform_sha256"], 48000, 192000, 120)
        self.assertEqual(report["envelope_version"], 1)
        self.assertEqual(report["windows"][0]["start_sample"], 48000)
        window = studio._read_json(report["windows"][0]["report_path"])
        envelope = window["video_studio_envelope"]
        self.assertEqual(envelope["fps"], 24)
        self.assertEqual(len(envelope["low"]), 72)
        self.assertGreater(max(envelope["low"]), 0)
        self.assertTrue(all(0 <= value <= 1 for band in ("low", "mid", "high", "onset") for value in envelope[band]))
        self.assertEqual(window["video_studio_music_observations"]["time_origin"], "window_samples")
        self.assertFalse(window["video_studio_music_observations"]["manual_grid_used"])

    def test_ui_metadata_uses_mergeable_lists(self):
        value = studio._ui_result("a.json", "audio_descriptor_path")
        self.assertEqual(value["ui"]["video_studio"], [{"audio_descriptor_path": "a.json"}])

    def test_cached_preview_true_peak_repair_preserves_master_and_generation(self):
        studio._write_audio(self.input / "source.wav", tone(frequency=18000))
        audition = self.audition()
        manifest = studio._read_json(audition)
        candidate = manifest["candidates"][0]
        master_hash = studio._file_hash(candidate["master_path"])
        preview = Path(candidate["preview_path"])
        boosted = preview.with_name("boosted.wav")
        studio._ffmpeg(["-i", str(preview), "-af", "volume=24dB", "-c:a", "pcm_f32le", str(boosted)])
        boosted.replace(preview)
        measured = studio._loudness(preview)
        candidate["loudness"].update(after=measured, measured_dbtp=float(measured["input_tp"]), measured_lufs=float(measured["input_i"]))
        candidate["file_hashes"]["preview_path"] = studio._file_hash(preview)
        studio._write_json(preview.parent / "candidate.json", candidate)
        studio._write_json(audition, manifest)
        self.assertGreater(candidate["loudness"]["measured_dbtp"], -1)
        with patch.object(studio, "_generate", side_effect=AssertionError("Regenerated full song")):
            self.audition(source_path=audition)
        repaired = studio._read_json(audition)["candidates"][0]
        self.assertLessEqual(repaired["loudness"]["measured_dbtp"], -1)
        self.assertLessEqual(float(studio._loudness(preview)["input_tp"]), -1)
        self.assertEqual(studio._file_hash(candidate["master_path"]), master_hash)

    def test_new_automatic_timing_cannot_be_immediately_approved(self):
        source = studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "dialogue.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_auto_alignment", side_effect=AssertionError("Unreviewed alignment executed")):
            with self.assertRaisesRegex(ValueError, "Prepare and review automatic timing"):
                self.prepare(audition, performance_mode="On-screen dialogue", dialogue_path=voice,
                    dialogue_text="A supplied spoken line", alignment_mode="Auto local alignment", approved=True)

    def test_dialogue_language_is_independent_of_song_language(self):
        studio._write_audio(self.input / "source.wav", tone())
        voice = studio._write_audio(self.input / "dialogue.wav", tone(seconds=1, frequency=170))
        audition = self.audition()
        manifest = studio._read_json(audition)
        manifest["request"]["language"] = "es"
        studio._write_json(audition, manifest)
        alignment = studio._write_json(self.input / "alignment.json", {"sample_rate": 48000, "mode": "On-screen dialogue", "status": "aligned",
            "waveform_sha256": studio._describe_audio(voice)["waveform_sha256"],
            "events": [{"start_sample": 0, "end_sample": 24000, "text": "A spoken English line", "confidence": 0.9}]})
        with patch.object(studio, "_analysis_models", return_value=[]), patch.object(studio, "_auto_alignment", return_value=alignment) as align:
            for language in ("auto", "en"):
                prepared = self.prepare(audition, performance_mode="On-screen dialogue", dialogue_path=voice,
                    dialogue_text="A spoken English line", alignment_mode="Auto local alignment", dialogue_language=language)
                self.assertEqual(align.call_args.kwargs["language"], language)
                self.assertEqual(prepared["settings"]["dialogue_language"], language)
        self.assertEqual(studio._read_json(audition)["request"]["language"], "es")

    def test_music_observations_keep_tracked_beats_and_exclude_extrapolated_head(self):
        waveform = torch.zeros(1, 2, 8 * 48000)
        pulse = torch.hann_window(600)
        for offset in range(2 * 48000, 8 * 48000, 24000):
            waveform[..., offset:offset + 600] = pulse
        observed = studio._music_observations({"waveform": waveform, "sample_rate": 48000}, 8 * 24, 3)
        self.assertEqual(observed["tempo_source"], "auto")
        self.assertEqual(observed["beats_per_bar"], 3)
        beats = [event for event in observed["events"] if event["kind"] == "beat"]
        self.assertGreaterEqual(len(beats), 6)
        self.assertTrue(all(event["sample"] == event["frame"] * 2000 for event in beats))
        self.assertTrue(all(event["frame"] in observed["native_report"]["tracked_beat_frames"] for event in beats))
        self.assertTrue(set(event["frame"] for event in beats).isdisjoint(observed["discarded_extrapolated_head_frames"]))
        self.assertTrue(observed["discarded_extrapolated_head_frames"])
        silent = studio._music_observations({"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}, 24, 4)
        self.assertEqual(silent["events"], [])
        self.assertEqual(silent["tempo_source"], "none")


if __name__ == "__main__":
    unittest.main()
