import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import torch


SPEC = importlib.util.spec_from_file_location("video_studio_qualification_test", Path(__file__).resolve().parents[1] / "tools/qualify_video_studio.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class QualificationTests(unittest.TestCase):
    def test_native_parity_checks_recorded_source_before_loading(self):
        TOOL._check_parity_source({"sampling_implementation": {"functions": "same"}}, {"functions": "same"})
        with self.assertRaisesRegex(ValueError, "native dependencies differ"):
            TOOL._check_parity_source({"sampling_implementation": {"functions": "old"}}, {"functions": "changed"})

    def test_native_parity_checks_loaded_artifacts_against_recorded_baseline(self):
        provenance = {"files": [{"role": "diffusion_model", "path": "model.safetensors", "sha256": "a" * 64}], "decoder_engine": {"path": "engine", "sha256": "b" * 64}, "recipe": "Baseline 7-step", "lora_strength": .75, "attention": "SageAttention auto / compile disabled"}
        source = {"sampling_implementation": {}, "model_provenance": provenance}
        TOOL._check_parity_source(source, {}, {**provenance, "measurements": {"ignored": "timing"}})
        with self.assertRaisesRegex(ValueError, "artifacts or settings differ"):
            TOOL._check_parity_source(source, {}, {**provenance, "lora_strength": 1.0})
        with self.assertRaisesRegex(ValueError, "artifacts or settings differ"):
            TOOL._check_parity_source(source, {}, {**provenance, "files": [{"role": "diffusion_model", "path": "model.safetensors", "sha256": "c" * 64}]})

    def test_native_latent_comparison_checks_both_channels_and_native_dtype(self):
        public = {"video": torch.ones(1, 24, 2, 2, 2, dtype=torch.bfloat16), "audio": torch.zeros(1, 32, 2, 8, dtype=torch.bfloat16)}
        private = {key: value.clone() for key, value in public.items()}
        self.assertTrue(TOOL.compare_native_latents(public, private)["passed"])
        private["audio"][0, 0, 0, 0] = .5
        result = TOOL.compare_native_latents(public, private)
        self.assertFalse(result["passed"])
        self.assertTrue(result["channels"]["video"]["exact"])
        self.assertEqual(result["channels"]["audio"]["max_absolute_error"], .5)
        private = {key: value.float() for key, value in public.items()}
        self.assertFalse(TOOL.compare_native_latents(public, private)["passed"])

    def test_native_latent_comparison_rejects_shapes_and_nonfinite_values(self):
        public = {"video": torch.zeros(2), "audio": torch.zeros(2)}
        result = TOOL.compare_native_latents(public, {"video": torch.zeros(3), "audio": torch.tensor([float("nan"), 0])})
        self.assertFalse(result["passed"])
        self.assertFalse(result["channels"]["video"]["shape_equal"])
        self.assertFalse(result["channels"]["audio"]["finite"])
        self.assertIsNone(result["channels"]["audio"]["max_absolute_error"])

    def test_public_parity_chain_invokes_native_nodes_independently_of_worker(self):
        video = torch.ones(1, 24, 2, 1, 1, dtype=torch.bfloat16)
        audio = torch.ones(1, 32, 2, 8, dtype=torch.bfloat16)
        result = lambda *values: types.SimpleNamespace(result=values)
        nested = types.SimpleNamespace(unbind=lambda: (video, audio))
        shot = {"prompt": "Short numeric test.", "native_frame_count": 5, "seed": 17}
        plan = {"width": 1088, "height": 1920}
        with mock.patch.object(TOOL.studio, "_sample_shot", side_effect=AssertionError("The public comparison must not call the worker")), mock.patch.object(TOOL.MiniMaxH3ReferenceToVideo, "execute", return_value=result("conditioning", {"samples": "initial"})) as condition, mock.patch.object(TOOL.MiniMaxH3SigmaShift, "execute", return_value=result("shifted")), mock.patch.object(TOOL.BasicGuider, "execute", return_value=result("guider")), mock.patch.object(TOOL.RandomNoise, "execute", return_value=result("noise")), mock.patch.object(TOOL.KSamplerSelect, "execute", return_value=result("sampler")) as select, mock.patch.object(TOOL.BasicScheduler, "execute", return_value=result("sigmas")) as schedule, mock.patch.object(TOOL.SamplerCustomAdvanced, "execute", return_value=result({"samples": nested}, {"samples": "not-selected"})):
            sampled = TOOL._public_baseline_chain(shot, plan, "guide", "references", "model", "clip", "reference-vae", "audio-vae", {})
        self.assertEqual(condition.call_args.args[4:8], (1088, 1920, 5, "match"))
        self.assertEqual(select.call_args.args, ("euler_ancestral",))
        self.assertEqual(schedule.call_args.args, ("shifted", "simple", 7, 1.0))
        self.assertTrue(torch.equal(sampled["video"], video))
        self.assertTrue(torch.equal(sampled["audio"], audio))

    def test_explicit_cache_migration_preserves_native_bytes_and_checks_evidence(self):
        studio = TOOL.studio
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "before.py"
            snapshot.write_bytes(Path(studio.__file__).read_bytes())
            evidence = {"schema": "video_studio.sampling_migration_evidence.v1", "source_snapshot_path": str(snapshot), "original_module_sha256": studio._file_hash(snapshot), "implementation": studio._sampling_implementation()}
            evidence_path = root / "evidence.json"
            studio._atomic_json(evidence_path, evidence)
            latent = root / "native.safetensors"
            latent.write_bytes(b"unchanged native bytes")
            spec = {"version": 1, "runtime_sha256": evidence["original_module_sha256"], "seed": 7}
            source = root / "generation.json"
            studio._atomic_json(source, {"identity": studio._digest(spec), "provenance": spec, "latent_path": str(latent), "latent_path_sha256": studio._file_hash(latent)})
            args = types.SimpleNamespace(generation_report=str(source), evidence=str(evidence_path), cache_directory=str(root / "cache"), output=str(root / "result.json"))
            result = TOOL.migrate_generation_cache(args)
            migrated = studio._read(result["generation_report"])
            self.assertEqual(Path(migrated["latent_path"]).read_bytes(), latent.read_bytes())
            self.assertIn("sampling_sha256", migrated["provenance"])
            self.assertNotIn("runtime_sha256", migrated["provenance"])
            self.assertTrue(source.is_file())
            evidence["implementation"]["functions"]["_sample_shot"] = "invalid"
            studio._atomic_json(evidence_path, evidence)
            with self.assertRaisesRegex(ValueError, "dependencies changed"):
                TOOL.migrate_generation_cache(args)

    def test_stream_comparison_is_exact_bounded_and_closes_generator(self):
        frames = torch.linspace(0, 1, 13 * 2 * 2 * 3).reshape(13, 2, 2, 3)
        closed = []
        def stream():
            try:
                yield frames[:8]
                yield frames[8:]
            finally:
                closed.append(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.f32"
            frames.numpy().tofile(path)
            timing = {"decode_and_cpu_transfer_seconds": 0.0}
            report = TOOL.compare_stream(stream(), path, frames.shape, timing)
        self.assertTrue(report["exact"])
        self.assertEqual(report["frames"], 13)
        self.assertEqual(report["largest_cpu_block"], 8)
        self.assertEqual(closed, [True])

    def test_stream_comparison_reports_pixel_and_frame_mismatches(self):
        frames = torch.zeros(4, 2, 2, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.f32"
            frames.numpy().tofile(path)
            def stream():
                yield torch.ones(3, 2, 2, 3)
            report = TOOL.compare_stream(stream(), path, frames.shape, {"decode_and_cpu_transfer_seconds": 0.0})
        self.assertFalse(report["exact"])
        self.assertEqual(report["max_absolute_error"], 1.0)
        self.assertEqual(report["frames"], 3)

    def test_stream_comparison_rejects_oversized_blocks(self):
        frames = torch.zeros(9, 2, 2, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.f32"
            frames.numpy().tofile(path)
            def stream():
                yield frames
            with self.assertRaisesRegex(ValueError, "bounded IMAGE"):
                TOOL.compare_stream(stream(), path, frames.shape, {"decode_and_cpu_transfer_seconds": 0.0})


if __name__ == "__main__":
    unittest.main()
