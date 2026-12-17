from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LogitsProcessorList

from test_music_director import music


class DirectorCancellationTests(unittest.TestCase):
    def test_generate_checks_each_denoising_step_and_preserves_existing_processors(self):
        nodes = music.studio.director
        cancelled = False
        observed = []

        def check_interrupt():
            if cancelled:
                raise music.studio.sequence.mm.InterruptProcessingException()

        def observer(input_ids, scores):
            observed.append(scores)
            return scores

        class Processor:
            tokenizer = None
            image_token_id = 111
            video_token_id = 222

            def apply_chat_template(self, *_args, **_kwargs):
                return {"input_ids": torch.tensor([[7, 8]]), "attention_mask": torch.ones((1, 2), dtype=torch.long)}

            def batch_decode(self, *_args, **_kwargs):
                return ["Finished."]

        class Model:
            device = torch.device("cpu")
            config = SimpleNamespace(image_token_id=111, video_token_id=None, canvas_length=256)

            def __init__(self):
                self.finished_steps = 0

            def generate(self, **kwargs):
                nonlocal cancelled
                for step in range(5):
                    cancelled = step == 1
                    scores = torch.randn((1, 256, 17))
                    result = kwargs["logits_processor"](kwargs["input_ids"], scores, cur_step=step)
                    if result is not scores:
                        raise AssertionError("Interrupt processing changed model scores")
                    self.finished_steps += 1
                raise AssertionError("Cancellation should have interrupted the second denoising step")

        model = Model()
        runtime = nodes.RuntimeConfig("local/fixture", "transformers_inprocess", "auto", "none", True, "unload_after_run", 20)
        options = nodes.BackendRunOptions(thinking_mode="off", seed=42, enable_telemetry=False)
        kwargs, sampling = nodes._guarded_sampling_kwargs("checkpoint_defaults")
        existing = LogitsProcessorList([observer])
        kwargs["logits_processor"] = existing
        rng_before = torch.random.get_rng_state().clone()
        with patch.object(nodes, "_load_transformers_model", return_value=(Processor(), model)), \
             patch.object(nodes, "_guarded_sampling_kwargs", return_value=(kwargs, sampling)), \
             patch.object(nodes, "_run_blocking_with_progress", side_effect=lambda _label, function, **_kwargs: function()), \
             patch.object(torch.cuda, "is_available", return_value=False), patch.object(torch.cuda, "device_count", return_value=0), \
             patch.object(music.studio.sequence.mm, "throw_exception_if_processing_interrupted", side_effect=check_interrupt):
            with self.assertRaises(music.studio.sequence.mm.InterruptProcessingException):
                nodes._run_transformers_detailed(runtime, "Music direction", None, 128, options)
        self.assertEqual(model.finished_steps, 1)
        self.assertEqual(len(observed), 2)
        self.assertEqual(existing, [observer])
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

    def test_interrupt_processor_is_a_noop_when_not_running_in_comfy(self):
        nodes = music.studio.director
        scores = torch.ones((1, 2, 3))
        with patch.dict(nodes.sys.modules, {"comfy.model_management": None}):
            self.assertIs(nodes._ComfyInterruptLogitsProcessor()(torch.tensor([[1, 2]]), scores), scores)


if __name__ == "__main__":
    unittest.main()
