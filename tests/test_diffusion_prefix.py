from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LogitsProcessorList
from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
    DiffusionGemmaGenerationConfig,
    DiffusionGemmaGenerationMixin,
    EntropyBoundSampler,
    EntropyBoundSamplerConfig,
    LinearTemperatureScheduleLogitsProcessor,
    StableAndConfidentStoppingCriteria,
)

from test_grounding_guard_integration import load_nodes_module


nodes = load_nodes_module()


class Tokenizer:
    all_special_ids = [0, 1]

    def encode(self, text, add_special_tokens):
        assert text == '{"change":' and add_special_tokens is False
        return [2, 3, 4]

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join({2: '{"', 3: "change", 4: '":', 5: "null", 6: "}"}.get(token_id, "?") for token_id in token_ids)


class DiffusionPrefixTests(unittest.TestCase):
    def make_prefix(self, **kwargs):
        values = dict(tokenizer=Tokenizer(), initial_input_length=2, max_new_tokens=16, canvas_length=8)
        values.update(kwargs)
        return nodes.DiffusionGemmaRetakePrefix(**values)

    def test_finite_allowlist_rejects_freeform_or_wrong_types(self):
        for mode in (None, True, 1, {}, "retake", '{"change":null', "RETAKE_JSON_V1"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "output_prefix_mode"):
                nodes.BackendRunOptions(output_prefix_mode=mode)
        self.assertEqual(nodes.BackendRunOptions().output_prefix_mode, "off")
        self.assertEqual(nodes.BackendRunOptions(output_prefix_mode="retake_json_v1").output_prefix_mode, "retake_json_v1")

    def test_roundtrip_and_special_tokens_are_validated(self):
        with patch.object(Tokenizer, "decode", return_value=' {"change":'):
            with self.assertRaisesRegex(ValueError, "round-trip"):
                self.make_prefix()
        with patch.object(Tokenizer, "all_special_ids", [3]):
            with self.assertRaisesRegex(ValueError, "special tokens"):
                self.make_prefix()

    def test_invalid_token_ids_or_insufficient_budget_fail_before_generation(self):
        for ids in ([], [False], [-1], [2.0]):
            with self.subTest(ids=ids), patch.object(Tokenizer, "encode", return_value=ids):
                with self.assertRaisesRegex(ValueError, "invalid token IDs"):
                    self.make_prefix()
        for kwargs in ({"max_new_tokens": 2}, {"canvas_length": 2}, {"initial_input_length": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make_prefix(**kwargs)

    def test_all_denoising_steps_all_batches_preserve_tail_and_native_temperature(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                guard = self.make_prefix()
                processors = LogitsProcessorList([
                    guard,
                    LinearTemperatureScheduleLogitsProcessor(t_min=0.4, t_max=0.8, max_denoising_steps=48),
                ])
                ids = torch.tensor([[7, 8], [9, 10]])
                for remaining in range(48, 0, -1):
                    scores = torch.arange(2 * 8 * 17, dtype=dtype).reshape(2, 8, 17) / 100
                    original_tail = scores[:, 3:, :].clone()
                    result = processors(ids, scores, cur_step=remaining)
                    temperature = 0.4 + 0.4 * (remaining / 48)
                    self.assertTrue(torch.equal(scores[:, 3:, :], original_tail))
                    self.assertTrue(torch.equal(result[:, 3:, :], original_tail / temperature))
                    self.assertEqual(result[:, :3, :].argmax(-1).tolist(), [[2, 3, 4], [2, 3, 4]])
                    distribution = torch.distributions.Categorical(logits=result[:, :3, :].float())
                    self.assertTrue(torch.isfinite(distribution.entropy()).all())
                    self.assertEqual(distribution.entropy().tolist(), [[0.0] * 3] * 2)
                    self.assertEqual(distribution.sample().tolist(), [[2, 3, 4], [2, 3, 4]])
                self.assertEqual(guard.first_canvas_calls, 48)
                self.assertEqual(guard.later_canvas_calls, 0)

    def test_later_canvases_are_unchanged(self):
        guard = self.make_prefix()
        for length in (10, 18, 26):
            scores = torch.randn(2, 8, 17)
            before = scores.clone()
            result = guard(torch.ones((2, length), dtype=torch.long), scores)
            self.assertIs(result, scores)
            self.assertTrue(torch.equal(result, before))
        self.assertEqual(guard.first_canvas_calls, 0)
        self.assertEqual(guard.later_canvas_calls, 3)

    def test_native_entropy_acceptance_renoise_and_adaptive_stopping(self):
        guard = self.make_prefix()
        sampler = EntropyBoundSampler(EntropyBoundSamplerConfig(entropy_bound=0.1), 8, 17, 48)
        stopping = StableAndConfidentStoppingCriteria(stability_threshold=1, confidence_threshold=0.005)
        ids = torch.tensor([[7, 8], [9, 10]])
        current = torch.zeros((2, 8), dtype=torch.long)
        uncertain = guard(ids, torch.zeros(2, 8, 17))
        denoiser = uncertain.argmax(-1)
        accepted = sampler.accept_canvas(current, denoiser, uncertain, cur_step=48)
        renoised = sampler.renoise_canvas(accepted, cur_step=48)
        self.assertEqual(accepted[:, :3].tolist(), [[2, 3, 4]] * 2)
        self.assertEqual(renoised[:, :3].tolist(), [[2, 3, 4]] * 2)
        self.assertFalse(stopping(denoiser, uncertain).any())
        self.assertFalse(stopping(denoiser, uncertain).any())
        confident = torch.full((2, 8, 17), -20.0)
        confident[:, :, 5] = 20.0
        confident = guard(ids, confident)
        denoiser = confident.argmax(-1)
        self.assertFalse(stopping(denoiser, confident).any())
        self.assertTrue(stopping(denoiser, confident).all())

    def test_native_shape_drift_and_prefix_fit_fail_closed(self):
        for ids, scores in (
            (torch.zeros(2), torch.zeros(1, 8, 17)),
            (torch.zeros(1, 2), torch.zeros(1, 17)),
            (torch.zeros(2, 2), torch.zeros(1, 8, 17)),
            (torch.zeros(1, 1), torch.zeros(1, 8, 17)),
            (torch.zeros(1, 2), torch.zeros(1, 2, 17)),
            (torch.zeros(1, 2), torch.zeros(1, 8, 4)),
        ):
            with self.subTest(ids=ids.shape, scores=scores.shape), self.assertRaises(ValueError):
                self.make_prefix()(ids, scores)

    def test_verification_checks_every_batch_without_changing_output(self):
        guard = self.make_prefix()
        guard(torch.tensor([[7, 8], [9, 10]]), torch.zeros(2, 8, 17))
        output = torch.tensor([[7, 8, 2, 3, 4, 5], [9, 10, 2, 3, 4, 6]])
        before = output.clone()
        proof = guard.verify(output)
        self.assertTrue(proof["generated_prefix_verified"])
        self.assertEqual(proof["generated_prefix_token_ids"], [[2, 3, 4], [2, 3, 4]])
        self.assertTrue(torch.equal(output, before))
        output[1, 2] = 9
        proof = guard.verify(output)
        self.assertFalse(proof["generated_prefix_verified"])
        self.assertEqual(proof["errors"], ["generated_prefix_token_mismatch"])
        self.assertEqual(output[1, 2].item(), 9)

    def test_verification_rejects_no_callback_truncation_and_empty_sequences(self):
        guard = self.make_prefix()
        proof = guard.verify(torch.tensor([[7, 8, 2, 3, 4]]))
        self.assertEqual(proof["errors"], ["prefix_processor_not_observed"])
        guard(torch.tensor([[7, 8]]), torch.zeros(1, 8, 17))
        self.assertFalse(guard.verify(torch.tensor([[7, 8, 2]]))["generated_prefix_verified"])
        self.assertFalse(guard.verify(torch.zeros(0, 5))["generated_prefix_verified"])


class DiffusionPrefixBackendTests(unittest.TestCase):
    def run_backend(self, mode="retake_json_v1", *, corrupt=False, cancel=False):
        observed = []
        completed = []

        class Processor:
            tokenizer = Tokenizer()
            image_token_id = 111
            video_token_id = 222

            def apply_chat_template(self, *_args, **_kwargs):
                return {"input_ids": torch.tensor([[7, 8]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}

            def batch_decode(self, sequences, skip_special_tokens):
                return [self.tokenizer.decode(row.tolist(), skip_special_tokens) for row in sequences]

        class Model:
            device = torch.device("cpu")
            config = SimpleNamespace(image_token_id=111, video_token_id=None, canvas_length=8)

            def generate(self, **kwargs):
                generation = DiffusionGemmaGenerationConfig(t_min=kwargs["t_min"], t_max=kwargs["t_max"], max_denoising_steps=kwargs["max_denoising_steps"])
                processors = DiffusionGemmaGenerationMixin._prepare_logits_processor(self, generation, kwargs["logits_processor"])
                for remaining in range(48, 0, -1):
                    scores = torch.zeros(1, 8, 17)
                    scores[:, :, 5] = 1
                    scores = processors(kwargs["input_ids"], scores, cur_step=remaining)
                    completed.append(remaining)
                result = scores.argmax(-1)
                if corrupt:
                    result[0, 0] = 9
                return torch.cat([kwargs["input_ids"], result], -1)

        def observer(_ids, scores):
            observed.append(scores[:, :3, :].argmax(-1).tolist())
            return scores

        def check_interrupt():
            if cancel and completed:
                raise RuntimeError("test cancellation")

        model = Model()
        config = nodes.RuntimeConfig("local/fixture", "transformers_inprocess", "auto", "none", True, "unload_after_run", 20)
        options = nodes.BackendRunOptions(thinking_mode="off", enable_telemetry=False, seed=123, output_prefix_mode=mode)
        kwargs, sampling = nodes._guarded_sampling_kwargs("checkpoint_defaults")
        kwargs["logits_processor"] = LogitsProcessorList([observer])
        prior_rng = torch.random.get_rng_state().clone()
        with patch.object(nodes, "_load_transformers_model", return_value=(Processor(), model)), \
             patch.object(nodes, "_guarded_sampling_kwargs", return_value=(kwargs, sampling)), \
             patch.object(nodes, "_run_blocking_with_progress", side_effect=lambda _label, function, **_kwargs: function()), \
             patch.object(torch.cuda, "is_available", return_value=False), patch.object(torch.cuda, "device_count", return_value=0), \
             patch.dict(nodes.sys.modules, {"comfy.model_management": SimpleNamespace(throw_exception_if_processing_interrupted=check_interrupt)}):
            if cancel:
                with self.assertRaisesRegex(RuntimeError, "test cancellation"):
                    nodes._run_transformers_detailed(config, "Retake it", None, 16, options)
                result = None
            else:
                result = nodes._run_transformers_detailed(config, "Retake it", None, 16, options)
        self.assertTrue(torch.equal(prior_rng, torch.random.get_rng_state()))
        self.assertEqual(kwargs["logits_processor"], [observer])
        return result, observed, completed, sampling

    def test_opt_in_uses_native_hook_observer_and_preserves_sampling_and_rng(self):
        result, observed, completed, sampling = self.run_backend()
        self.assertEqual(len(completed), 48)
        self.assertEqual(observed, [[[2, 3, 4]]] * 48)
        self.assertTrue(result.output_prefix["generated_prefix_verified"])
        self.assertEqual(result.output_prefix["first_canvas_calls"], 48)
        self.assertTrue(result.decoded_text.startswith('{"change":'))
        self.assertEqual(result.decoded_text, result.native_decoded_text)
        self.assertEqual(result.effective_sampling, sampling)

    def test_default_off_preserves_existing_scores_and_does_not_tokenize_prefix(self):
        with patch.object(Tokenizer, "encode", side_effect=AssertionError("off must not tokenize a prefix")):
            result, observed, completed, sampling = self.run_backend("off")
        self.assertEqual(result.output_prefix, {})
        self.assertEqual(observed, [[[5, 5, 5]]] * 48)
        self.assertEqual(result.effective_sampling, sampling)

    def test_failed_verification_preserves_unrepaired_text_for_audit(self):
        result, *_ = self.run_backend(corrupt=True)
        self.assertFalse(result.output_prefix["generated_prefix_verified"])
        self.assertEqual(result.output_prefix["errors"], ["generated_prefix_token_mismatch"])
        self.assertTrue(result.native_decoded_text.startswith('?change":'))
        self.assertEqual(result.decoded_text, result.native_decoded_text)

    def test_cancellation_stops_before_next_constraint_or_observer_call(self):
        result, observed, completed, _sampling = self.run_backend(cancel=True)
        self.assertIsNone(result)
        self.assertEqual(completed, [48])
        self.assertEqual(observed, [[[2, 3, 4]]])

    def test_invalid_options_reject_before_loading_or_unsupported_backend_calls(self):
        options = nodes.BackendRunOptions(output_prefix_mode="retake_json_v1")
        config = nodes.RuntimeConfig("unused", "transformers_inprocess", "auto", "none", True, "unload_after_run", 20)
        with patch.object(nodes, "_load_transformers_model", side_effect=AssertionError("no model load")):
            with self.assertRaisesRegex(ValueError, "thinking_mode=off"):
                nodes._run_transformers_detailed(config, "Retake it", None, 16, options)
            options.output_prefix_mode = "arbitrary"
            with self.assertRaisesRegex(ValueError, "output_prefix_mode"):
                nodes._run_transformers_detailed(config, "Retake it", None, 16, options)
        config.backend = "gguf_cli"
        options = nodes.BackendRunOptions(output_prefix_mode="retake_json_v1", thinking_mode="off")
        with patch.object(nodes, "_run_backend", side_effect=AssertionError("no fallback backend")):
            with self.assertRaisesRegex(ValueError, "in-process"):
                nodes._run_backend_detailed(config, "Retake it", None, 16, options)


if __name__ == "__main__":
    unittest.main()
