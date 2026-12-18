import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys
import types
from unittest import mock

from PIL import Image
import torch

SPEC = importlib.util.spec_from_file_location("video_studio_qualification_cases_test", Path(__file__).resolve().parents[1] / "tools/build_video_studio_qualification.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)
studio = BUILDER.studio
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import normalize_video_studio_fixture_audio as NORMALIZER
import import_video_studio_qualification_cache as IMPORTER


class QualificationCaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.media = self.root / "source.wav"
        self.media.write_bytes(b"fixture-waveform")
        self.image = self.root / "identity.png"
        Image.new("RGB", (32, 32), "blue").save(self.image)
        self.face = self.root / "face.png"
        Image.new("RGB", (32, 32), "green").save(self.face)
        self.audio_path = self.root / "audio.json"
        self.audio = {"schema": "video_studio.audio.v1", "master_path": str(self.media), "guide_path": str(self.media), "delivery_path": str(self.media), "sample_rate": 48000, "sample_count": 180 * 48000, "waveform_sha256": "b" * 64, "guide_waveform_sha256": "b" * 64, "guide_file_sha256": studio._file_hash(self.media), "excerpt_start_sample": 24000, "excerpt_end_sample": 24000 + 8 * 48000, "performance_mode": "Natural", "approved": True}
        studio._atomic_json(self.audio_path, self.audio)
        self.continuation_audio_path = self.root / "continuation_audio.json"
        studio._atomic_json(self.continuation_audio_path, {**self.audio, "excerpt_end_sample": 24000 + 16 * 48000})
        self.refs = [{"path": str(self.image), "role": "lead presenter"}, {"path": str(self.face), "role": "same presenter's face"}]
        self.baseline = studio.build_sequence(str(self.audio_path), json.dumps({"shots": [{"id": "performance-01", "duration_seconds": 8, "seed": 26090601, "prompt": "[Shot 1] The presenter performs."}]}), json.dumps(self.refs), duration_seconds=8)
        self.baseline["approved"] = True
        self.baseline_path = self.root / "baseline.json"
        studio._atomic_json(self.baseline_path, self.baseline)
        names = {"diffusion_model": "minimax_h3_ref2va.safetensors", "lora": studio.REF2VA_LORA, "text_encoder": "text.safetensors", "reference_vae": "video.safetensors", "audio_vae": "audio.safetensors"}
        files = []
        for role, name in names.items():
            path = self.root / name
            path.write_bytes(role.encode())
            files.append({"role": role, "path": str(path), "sha256": studio._file_hash(path)})
        engine = self.root / "decoder.engine"
        engine.write_bytes(b"engine")
        self.provenance_path = self.root / "generation.json"
        studio._atomic_json(self.provenance_path, {"model_provenance": {"schema": "video_studio.model_recipe.v1", "files": files, "lora_strength": 0.75, "attention": "SageAttention auto / compile disabled", "recipe": "Baseline 7-step", "decoder_engine": {"path": str(engine), "sha256": studio._file_hash(engine)}}})
        audio = mock.patch.object(studio, "_read_audio_slice", side_effect=lambda path, start, end, rate: {"waveform": torch.zeros(1, 2, 16), "sample_rate": rate})
        audio.start()
        self.addCleanup(audio.stop)
        roots = mock.patch.object(BUILDER.folder_paths, "get_folder_paths", return_value=[str(self.root)])
        roots.start()
        self.addCleanup(roots.stop)

    def build(self, **kwargs):
        kwargs.setdefault("continuation_audio_descriptor_path", str(self.continuation_audio_path))
        return BUILDER.build_cases(str(self.baseline_path), str(self.provenance_path), str(self.root / "cases"), cache_directory=str(self.root / "cache"), **kwargs)[1]

    def test_finite_cases_preserve_baseline_and_leave_manual_reviews_pending(self):
        manifest = self.build()
        self.assertEqual(manifest["case_count"], 14)
        self.assertFalse(manifest["submitted"])
        self.assertEqual(sum(case["status"] == "ready" for case in manifest["cases"]), 10)
        self.assertTrue(all(case["quality_review"]["status"] == "pending" for case in manifest["cases"]))
        cases = {case["id"]: case for case in manifest["cases"]}
        self.assertEqual(cases["performance-seed1-baseline7"]["sequence_manifest_path"], str(self.baseline_path))
        for name in ("performance-seed1-turbo4", "continuation-seed1-baseline7", "continuation-seed1-turbo4"):
            plan = studio._read(cases[name]["sequence_manifest_path"])
            self.assertEqual(plan["shots"][0]["prompt"], self.baseline["shots"][0]["prompt"])
            self.assertEqual(plan["shots"][0]["seed"], 26090601)
        first_key = cases["performance-seed1-baseline7"]["cache_stages"][0]["generation_identity"]
        self.assertEqual(cases["continuation-seed1-baseline7"]["cache_stages"][0]["generation_identity"], first_key)
        self.assertIsNone(cases["continuation-seed1-baseline7"]["cache_stages"][1]["generation_identity"])
        continuation = studio._read(cases["continuation-seed1-baseline7"]["sequence_manifest_path"])["shots"][1]["prompt"]
        self.assertIn("The presenter performs.", continuation)
        for section in ("Action:", "Camera:", "Boundary:", "References:"):
            self.assertEqual(continuation.count(section), 1)
        job = studio._read(cases["performance-seed1-turbo4"]["api_job_path"])
        self.assertEqual(job["1"]["inputs"]["recipe"], "Turbo 4-step (unqualified)")
        self.assertEqual(job["3"]["inputs"], {"stage": "Render", "takes": ["2", 0]})

    def test_supplied_dialogue_requires_verified_complete_events(self):
        dialogue = copy.deepcopy(self.audio)
        dialogue["performance_mode"] = "On-screen dialogue"
        dialogue["alignment"] = {"status": "verified", "sample_rate": 48000, "events": [{"start_sample": 48000, "end_sample": 96000, "text": "Provided spoken words."}]}
        path = self.root / "dialogue.json"
        studio._atomic_json(path, dialogue)
        manifest = self.build(dialogue_descriptor_path=str(path))
        self.assertEqual(sum(case["status"] == "ready" for case in manifest["cases"]), 14)
        spoken = next(case for case in manifest["cases"] if case["kind"] == "dialogue")
        self.assertIn("Provided spoken words.", studio._read(spoken["sequence_manifest_path"])["shots"][0]["prompt"])
        dialogue["alignment"]["status"] = "unverified"
        studio._atomic_json(path, dialogue)
        with self.assertRaisesRegex(ValueError, "verified timing"):
            self.build(dialogue_descriptor_path=str(path))

    def test_cache_prediction_matches_renderer_records_for_clean_and_tail_first_references(self):
        plan = studio.build_sequence(str(self.continuation_audio_path), json.dumps({"shots": [
            {"id": "opening", "duration_seconds": 8, "prompt": "The presenter walks forward."},
            {"id": "continuation", "duration_seconds": 8, "boundary": "continue", "prompt": "The presenter turns toward the camera."},
        ]}), json.dumps(self.refs), duration_seconds=16)
        plan["approved"] = True
        path, cache = self.root / "pair.json", self.root / "cache"
        studio._atomic_json(path, plan)
        provenance = studio._read(self.provenance_path)["model_provenance"]
        decoder = types.SimpleNamespace(iter_decode_frames=lambda *args, **kwargs: None,
            first_stage_model=types.SimpleNamespace(decoder_runner=types.SimpleNamespace(model_path=provenance["decoder_engine"]["path"])))

        def plate(latent, decoder, path, tail_path, keep, width, height, timings, _progress=None):
            path.write_bytes(f"plate:{latent}".encode())
            tail_path.write_bytes(f"tail:{latent}".encode())
            return {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}

        with mock.patch.object(studio, "_sample_shot", side_effect=lambda shot, *args: {"video": torch.full((1, 24, 1, 1, 1), float(shot["start_frame"]), dtype=torch.float16)}), \
                mock.patch.object(studio, "_clean_plate", side_effect=plate), \
                mock.patch.object(torch.cuda, "is_initialized", return_value=False):
            output = studio.H3SequenceRender().render(str(path), types.SimpleNamespace(model_options={}), None, None, None,
                decoder, "Baseline 7-step", json.dumps(provenance), str(cache))
        takes = studio._read(output["result"][0])["shots"]
        predictions = BUILDER._planned_cache(plan, "Baseline 7-step", provenance, cache)
        for take, predicted, layout in zip(takes, predictions, ("clean", "tail_first")):
            with self.subTest(layout=layout):
                record = studio._read(cache / "generations" / take["provenance"]["generation_identity"] / "generation.json")
                self.assertEqual(predicted["generation_spec"], record["provenance"])
                self.assertEqual(predicted["generation_identity"], take["provenance"]["generation_identity"])
                self.assertEqual(predicted["decode_identity"], take["provenance"]["decode_identity"])
                self.assertEqual(predicted["generation_spec"]["reference_layout"], layout)
                self.assertTrue(predicted["generation_cached"] and predicted["decode_cached"])

    def test_eight_second_audio_does_not_fabricate_continuation_approval(self):
        self.audio["excerpt_end_sample"] = self.audio["excerpt_start_sample"] + 8 * 48000
        studio._atomic_json(self.audio_path, self.audio)
        manifest = self.build(continuation_audio_descriptor_path=None)
        continuation = [case for case in manifest["cases"] if case["kind"] == "continuation"]
        self.assertEqual(len(continuation), 2)
        self.assertTrue(all(case["status"] == "blocked" for case in continuation))

    def test_builder_preserves_reviewed_evidence_and_never_rehashes_model_artifacts(self):
        with mock.patch.object(studio, "_model_file_hash", side_effect=AssertionError("Planning must not rehash model artifacts")):
            manifest = self.build()
        self.assertIn("not a recipe benchmark", manifest["timing_protocol"]["cache_hits"])
        manifest["cases"][0]["quality_review"]["identity"] = True
        path = self.root / "cases/cases.json"
        studio._atomic_json(path, manifest)
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "reviews have begun"):
            self.build()
        self.assertEqual(path.read_bytes(), original)

    def test_builder_preserves_submitted_campaign_even_before_creative_review(self):
        manifest = self.build()
        manifest["submitted"] = True
        path = self.root / "cases/cases.json"
        studio._atomic_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "jobs have been submitted"):
            self.build()
        self.assertTrue(studio._read(path)["submitted"])

    def test_builder_rejects_longer_delivery_in_short_qualification(self):
        with self.assertRaisesRegex(ValueError, "exactly match"):
            self.build(audio_descriptor_path=str(self.continuation_audio_path))

    def test_normalization_keeps_submissions_reviews_old_plans_and_sampling_keys(self):
        manifest = self.build()
        case = next(case for case in manifest["cases"] if case["id"] == "performance-seed1-turbo4")
        path = Path(case["sequence_manifest_path"])
        plan = studio._read(path)
        plan["audio_descriptor_path"] = str(self.continuation_audio_path)
        studio._atomic_json(path, plan)
        before = path.read_bytes()
        case["submissions"] = [{"prompt_id": "actual-submission"}]
        case["quality_review"]["identity"] = True
        manifest["cases"] = [case]
        manifest["submitted"] = True
        cases_path = self.root / "cases/cases.json"
        studio._atomic_json(cases_path, manifest)
        receipt = NORMALIZER.normalize_campaign(str(cases_path), str(self.audio_path), str(self.continuation_audio_path))
        result = studio._read(cases_path)
        normalized = result["cases"][0]
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(normalized["submissions"], case["submissions"])
        self.assertEqual(normalized["quality_review"], case["quality_review"])
        self.assertTrue(result["submitted"])
        self.assertEqual(normalized["cache_stages"][0]["generation_identity"], case["cache_stages"][0]["generation_identity"])
        self.assertTrue(receipt["records"][0]["generation_keys_unchanged"])
        self.assertNotEqual(normalized["sequence_manifest_path"], str(path))
        self.assertEqual(studio._read(normalized["sequence_manifest_path"])["audio_descriptor_path"], str(self.audio_path))

    def test_normalization_rejects_changed_start_or_guide_bytes(self):
        altered = {**self.audio, "excerpt_start_sample": 25000, "excerpt_end_sample": 25000 + 8 * 48000}
        target = self.root / "altered.json"
        studio._atomic_json(target, altered)
        with self.assertRaisesRegex(ValueError, "cannot change"):
            NORMALIZER.normalize_plan(self.baseline, self.audio_path, target)
        other = self.root / "other.wav"
        other.write_bytes(b"different guide")
        studio._atomic_json(target, {**self.audio, "guide_path": str(other), "guide_file_sha256": studio._file_hash(other)})
        with self.assertRaisesRegex(ValueError, "identical guide files"):
            NORMALIZER.normalize_plan(self.baseline, self.audio_path, target)

    def test_production_cache_import_preserves_source_bytes_and_rewrites_only_artifact_paths(self):
        source = self.root / "source_cache"
        spec = {"seed": 17}
        generation_id, decode_id = studio._digest(spec), studio._digest({"decode": 17})
        native = source / "generations" / generation_id / "samples.safetensors"
        native.parent.mkdir(parents=True)
        native.write_bytes(b"native dtype bytes")
        plate = source / "plates" / decode_id / "clean.mkv"
        plate.parent.mkdir(parents=True)
        plate.write_bytes(b"clean plate bytes")
        tail = plate.with_name("tail.safetensors")
        tail.write_bytes(b"exact float tail")
        generation = {"identity": generation_id, "provenance": spec, "latent_path": str(native), "latent_path_sha256": studio._file_hash(native), "measurements": {"original_sampling_seconds": 17}}
        decoded = {"identity": decode_id, "path": str(plate), "path_sha256": studio._file_hash(plate), "tail_path": str(tail), "tail_path_sha256": studio._file_hash(tail)}
        studio._atomic_json(native.parent / "generation.json", generation)
        studio._atomic_json(plate.parent / "plate.json", decoded)
        studio._atomic_json(plate.parent / "review.json", {"accepted": True})
        source_bytes = {str(path): path.read_bytes() for path in (native, plate, tail, native.parent / "generation.json", plate.parent / "plate.json")}
        predicted = [{"id": "performance-01", "generation_identity": generation_id, "generation_cached": True, "decode_identity": decode_id, "decode_cached": True}]
        target = self.root / "production_cache"
        with mock.patch.object(IMPORTER, "_planned_cache", return_value=predicted):
            result = IMPORTER.import_cache(str(self.baseline_path), str(self.provenance_path), str(source), str(target), str(self.root / "import.json"))
        self.assertEqual(result["imported_stages"], 2)
        self.assertFalse(result["acceptance_imported"])
        imported = studio._read(target / "generations" / generation_id / "generation.json")
        self.assertEqual(imported["provenance"], generation["provenance"])
        self.assertEqual(imported["measurements"], generation["measurements"])
        self.assertEqual(Path(imported["latent_path"]).read_bytes(), native.read_bytes())
        self.assertTrue(Path(imported["latent_path"]).is_relative_to(target))
        self.assertFalse((target / "plates" / decode_id / "review.json").exists())
        self.assertEqual(source_bytes, {path: Path(path).read_bytes() for path in source_bytes})
        imported_native = Path(imported["latent_path"])
        with mock.patch.object(IMPORTER, "_planned_cache", return_value=predicted):
            second = IMPORTER.import_cache(str(self.baseline_path), str(self.provenance_path), str(source), str(target), str(self.root / "import-second.json"))
        self.assertEqual(second["imported_stages"], 0)
        self.assertTrue(imported_native.is_file())

    def test_cache_import_file_refuses_conflicts_and_has_verified_copy_fallback(self):
        source, destination = self.root / "immutable.bin", self.root / "existing.bin"
        source.write_bytes(b"original")
        destination.write_bytes(b"keep user bytes")
        with self.assertRaisesRegex(ValueError, "different artifact"):
            IMPORTER._import_file(source, destination, studio._file_hash(source))
        self.assertEqual(destination.read_bytes(), b"keep user bytes")
        copied = self.root / "copied.bin"
        with mock.patch.object(IMPORTER.os, "link", side_effect=OSError(IMPORTER.errno.EXDEV, "cross device")):
            method = IMPORTER._import_file(source, copied, studio._file_hash(source))
        self.assertEqual(method, "copy")
        self.assertEqual(copied.read_bytes(), source.read_bytes())
        self.assertEqual(list(self.root.glob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
