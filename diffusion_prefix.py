"""Opt-in syntax prefixes through DiffusionGemma's native logits processor API."""

from __future__ import annotations

from typing import Any


RETAKE_JSON_PREFIX = '{"change":'
OUTPUT_PREFIX_MODES = ("off", "retake_json_v1")


def validate_output_prefix_mode(mode: str) -> None:
    if not isinstance(mode, str) or mode not in OUTPUT_PREFIX_MODES:
        raise ValueError("output_prefix_mode must be off or retake_json_v1")


class DiffusionGemmaRetakePrefix:
    """Constrain only the fixed schema opening, never a field's value."""

    def __init__(self, tokenizer: Any, initial_input_length: int, max_new_tokens: int, canvas_length: int):
        self.token_ids = tuple(tokenizer.encode(RETAKE_JSON_PREFIX, add_special_tokens=False))
        if not self.token_ids or any(type(token_id) is not int or token_id < 0 for token_id in self.token_ids):
            raise ValueError("Retake prefix tokenizer returned invalid token IDs")
        if set(self.token_ids).intersection(tokenizer.all_special_ids):
            raise ValueError("Retake prefix must not contain special tokens")
        if tokenizer.decode(list(self.token_ids), skip_special_tokens=False) != RETAKE_JSON_PREFIX:
            raise ValueError("Retake prefix does not round-trip through the installed tokenizer")
        if len(self.token_ids) > min(int(max_new_tokens), int(canvas_length)):
            raise ValueError("Retake prefix does not fit the generation budget and first canvas")
        if int(initial_input_length) <= 0:
            raise ValueError("Retake prefix requires the prepared input length")
        self.initial_input_length = int(initial_input_length)
        self.first_canvas_calls = 0
        self.later_canvas_calls = 0

    def __call__(self, input_ids, scores):
        if input_ids.ndim != 2 or scores.ndim != 3 or input_ids.shape[0] != scores.shape[0]:
            raise ValueError("Retake prefix requires [batch, input] IDs and [batch, canvas, vocabulary] logits")
        input_length = int(input_ids.shape[-1])
        if input_length < self.initial_input_length:
            raise ValueError("Retake prefix input length moved before the prepared prompt")
        if input_length > self.initial_input_length:
            self.later_canvas_calls += 1
            return scores
        if len(self.token_ids) > scores.shape[1] or max(self.token_ids) >= scores.shape[2]:
            raise ValueError("Retake prefix does not fit the native canvas or vocabulary")
        # Native temperature scaling preserves this one-token distribution.
        scores[:, :len(self.token_ids), :].fill_(float("-inf"))
        for position, token_id in enumerate(self.token_ids):
            scores[:, position, token_id] = 0.0
        self.first_canvas_calls += 1
        return scores

    def verify(self, sequences) -> dict[str, Any]:
        observed = []
        errors = []
        if self.first_canvas_calls == 0:
            errors.append("prefix_processor_not_observed")
        if sequences.ndim != 2 or sequences.shape[0] == 0:
            errors.append("generated_sequence_shape_invalid")
        else:
            observed = sequences[:, self.initial_input_length:self.initial_input_length + len(self.token_ids)].tolist()
            if any(row != list(self.token_ids) for row in observed):
                errors.append("generated_prefix_token_mismatch")
        return {
            "mode": "retake_json_v1",
            "prefix": RETAKE_JSON_PREFIX,
            "token_ids": list(self.token_ids),
            "initial_input_length": self.initial_input_length,
            "first_canvas_calls": self.first_canvas_calls,
            "later_canvas_calls": self.later_canvas_calls,
            "generated_prefix_token_ids": observed,
            "generated_prefix_verified": not errors,
            "errors": errors,
        }
