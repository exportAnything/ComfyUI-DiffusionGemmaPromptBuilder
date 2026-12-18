from __future__ import annotations

import copy
import json
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from test_model_target_profile_nodes import load_nodes_module


# Model-authored v1 captions: missing quote body and sign text key.
RECORDED_CAPTIONS = {'quote_726413': {'compositional_deconstruction': {'background': 'A solid, uniform deep blue background with '
                                                                 'no texture, gradients, or environmental '
                                                                 'details. The lighting is perfectly flat '
                                                                 'with even exposure across the entire '
                                                                 'frame.',
                                                   'elements': [{'bbox': [200, 150, 700, 850],
                                                                 'desc': 'Large, bold white sans-serif '
                                                                         'typography arranged in three '
                                                                         'centered lines. The text is sharp '
                                                                         'and high-contrast.',
                                                                 'type': 'obj'},
                                                                {'bbox': [750, 350, 850, 650],
                                                                 'desc': 'Smaller white sans-serif text '
                                                                         'positioned at the bottom center '
                                                                         'under the main quote.',
                                                                 'text': '- News Man',
                                                                 'type': 'text'}]},
                  'high_level_description': 'A minimalist flat typographic graphic featuring a white quote '
                                            'on a solid deep blue rectangular panel.',
                  'style_description': {'aesthetics': 'minimalist, flat design, high contrast, clean '
                                                      'typography',
                                        'color_palette': ['#00008B', '#FFFFFF'],
                                        'lighting': 'flat studio lighting, no shadows, no highlights, '
                                                    'uniform brightness throughout',
                                        'medium': 'graphic'}},
 'quote_726414': {'compositional_deconstruction': {'background': 'A solid, uniform deep blue background with '
                                                                 'no textures, gradients, or lighting '
                                                                 'effects. The exposure is flat and even '
                                                                 'across the entire rectangular plane.',
                                                   'elements': [{'bbox': [200, 100, 700, 900],
                                                                 'desc': 'Large, bold white sans-serif '
                                                                         'typography arranged in three clean '
                                                                         'lines. The contrast is high '
                                                                         'against the deep blue background.',
                                                                 'type': 'obj'},
                                                                {'bbox': [750, 350, 850, 650],
                                                                 'desc': 'Smaller white sans-serif credit '
                                                                         'text located at the bottom center '
                                                                         'of the panel.',
                                                                 'text': '- News Man',
                                                                 'type': 'text'}]},
                  'high_level_description': 'A minimalist flat typographic graphic featuring a quote in '
                                            'white text on a solid deep blue rectangular background.',
                  'style_description': {'aesthetics': 'minimal flat typographic graphic, high contrast, '
                                                      'clean, modern',
                                        'color_palette': ['#00008B', '#FFFFFF'],
                                        'lighting': 'flat lighting, no shadows, highlights, or light sources',
                                        'medium': 'graphic'}},
 'sign_726413': {'compositional_deconstruction': {'background': 'A solid, clean cream-colored background '
                                                                'with no texture, gradients, or patterns. '
                                                                'The lighting is perfectly flat and uniform '
                                                                'with no shadows or light sources.',
                                                  'elements': [{'bbox': [300, 200, 700, 800],
                                                                'desc': "The word 'CLOSED' rendered in "
                                                                        'large, dark, bold sans-serif '
                                                                        'typography. The letters are '
                                                                        'perfectly centered horizontally and '
                                                                        'vertically, with generous negative '
                                                                        'space (margins) surrounding the '
                                                                        'entire word.',
                                                                'type': 'text'}]},
                 'high_level_description': "A minimalist, flat square graphic featuring the word 'CLOSED' in "
                                           'bold dark letters on a solid cream background.',
                 'style_description': {'aesthetics': 'Minimalist, flat design, clean, graphic art.',
                                       'color_palette': ['#F5F5DC', '#000000'],
                                       'lighting': 'Flat, even lighting with no shadows, highlights, or '
                                                   'dynamic range.',
                                       'medium': 'graphic design'}}}


class IdeogramCopyRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = load_nodes_module()

    def runtime(self):
        return self.nodes.RuntimeConfig(model_path='unused', backend='transformers_inprocess', dtype='auto',
            quantization='none', local_files_only=True, unload_policy='unload_after_run', max_memory_gb=20,
            status={'ready': True, 'supports_pixels': True})

    def context(self):
        return self.nodes.GemmaContext(user_prompt='Make a flat typographic sign. Keep the real leaf illustration.',
            source='none', media_metadata={'source': 'none'})

    def target(self, approved='CLOSED', **kwargs):
        return self.nodes.TargetProfileConfig(target_profile='ideogram4', ideogram_exact_text=approved,
            ideogram_json_output=True, ideogram_aspect_ratio='3:4', **kwargs)

    def caption(self, blocks=('CLOSED',)):
        return {'high_level_description': 'Flat typographic sign.',
            'style_description': {'aesthetics': 'minimal', 'lighting': 'uniform', 'medium': 'graphic_design', 'art_style': 'flat'},
            'compositional_deconstruction': {'background': 'White.', 'elements': [
                {'type': 'text', 'text': text, 'bbox': [100 + index * 100, 200, 190 + index * 100, 800], 'desc': 'Literal typography.'}
                for index, text in enumerate(blocks)]}}

    def packet(self, caption=None):
        return {'ltx_prompt': '', 'ideogram_prompt': caption if caption is not None else self.caption(),
            'minimax_h3_prompt': '', 'negative_prompt': '', 'scene_segments': [], 'metadata': {'target_profile': 'ideogram4'}}

    def archived(self, case):
        return self.packet(copy.deepcopy(RECORDED_CAPTIONS[case]))

    def missing(self):
        return self.archived('sign_726413')

    def run_packet(self, responses, *, target=None, legacy=False, **kwargs):
        self.calls = []
        def backend(config, prompt, media, tokens, options, node_id=None):
            self.calls.append({'prompt': prompt, 'media': media, 'tokens': tokens, 'options': copy.copy(options)})
            value = responses[len(self.calls) - 1]
            if isinstance(value, BaseException):
                raise value
            self.nodes._director_metric_append_call({'stage': options.stage, 'seed': options.seed})
            return self.nodes.BackendRunResult(decoded_text=value if isinstance(value, str) else json.dumps(value),
                stage=options.stage, effective_sampling={'profile': options.sampling_profile, 'seed': options.seed},
                timing={'total_seconds': .01})
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.nodes, '_run_backend_detailed', side_effect=backend))
            stack.enter_context(patch.object(self.nodes, '_run_backend', side_effect=AssertionError('Unbounded legacy dispatch')))
            stack.enter_context(patch.object(self.nodes, '_maybe_unload'))
            if legacy:
                return self.nodes._run_generation_packet_legacy(self.runtime(), self.context(), target or self.target(),
                    runtime_required=True, max_new_tokens=1280, max_output_chars=8000, **kwargs)
            return self.nodes._run_generation_packet(self.runtime(), self.context(), target or self.target(),
                runtime_required=True, max_new_tokens=1280, max_output_chars=8000,
                grounding_guard_config={'mode': 'strict', 'seed': 726413}, **kwargs)

    def test_recorded_missing_body_and_missing_text_key_block_raw_even_after_normalization(self):
        for case, approved in [('quote_726413', 'This editing app makes gen AI easier than ever - News Man'),
                               ('quote_726414', 'This editing app makes gen AI easier than ever - News Man'),
                               ('sign_726413', 'CLOSED')]:
            with self.subTest(case=case):
                packet = self.archived(case)
                raw = packet['ideogram_prompt']
                self.assertEqual(self.nodes._ideogram_exact_text_reasons(raw, approved, True), ['ideogram_exact_text_mismatch'])
                normalized = self.nodes._ideogram_prompt_value_to_text(raw, self.context().user_prompt, '3:4', '', approved, True, 8000)
                ready, reasons = self.nodes._packet_generation_readiness(packet, self.context(), self.target(approved), normalized, {'source': 'none'})
                self.assertFalse(ready)
                self.assertIn('ideogram_exact_text_mismatch', reasons)
        self.assertNotIn('text', self.missing()['ideogram_prompt']['compositional_deconstruction']['elements'][0])

    def test_malformed_caption_is_reported_without_incidental_type_errors(self):
        for value in (None, [], 3, 'bad json', {}, {'compositional_deconstruction': None},
                      {'compositional_deconstruction': {'elements': None}},
                      {'compositional_deconstruction': {'elements': [None]}}):
            with self.subTest(value=value):
                self.assertEqual(self.nodes._ideogram_exact_text_reasons(value, 'CLOSED', True), ['ideogram_caption_invalid'])

    def test_exact_partitions_and_native_boxes_pass_without_mutation(self):
        for blocks in [('CLOSED',), ('This editing app makes gen AI easier than ever', '- News Man'),
                       ('ALBA', 'BOTANICAL', 'HAND WASH', '300 mL')]:
            value = self.caption(blocks)
            value['compositional_deconstruction']['elements'].insert(1, {'type': 'obj', 'bbox': [200, 20, 300, 100], 'desc': 'Leaf.'})
            before = copy.deepcopy(value)
            self.assertEqual(self.nodes._ideogram_exact_text_reasons(value, ' '.join(blocks), True), [])
            self.assertEqual(self.nodes._ideogram_exact_text_reasons(json.dumps(value), ' '.join(blocks), True), [])
            self.assertEqual(value, before)

    def test_case_punctuation_whitespace_extra_copy_and_nonstring_are_not_normalized_away(self):
        for blocks in [('closed',), ('CLOSED!',), (' CLOSED',), ('CLOSED', 'EXTRA'), ('CLOSED', ''), ('CLOSED', 12)]:
            self.assertEqual(self.nodes._ideogram_exact_text_reasons(self.caption(blocks), 'CLOSED', True), ['ideogram_exact_text_mismatch'])
        value = self.caption()
        value['compositional_deconstruction']['elements'].append({'type': 'obj', 'text': 'EXTRA', 'desc': 'Leaf.'})
        self.assertEqual(self.nodes._ideogram_exact_text_reasons(value, 'CLOSED', True), ['ideogram_exact_text_mismatch'])
        quote = 'This editing app makes gen AI easier than ever - News Man'
        self.assertEqual(self.nodes._ideogram_exact_text_reasons(self.caption((quote, '- News Man')), quote, True), ['ideogram_exact_text_mismatch'])

    def test_unconfigured_copy_and_plain_text_remain_optional(self):
        self.assertEqual(self.nodes._ideogram_exact_text_reasons(None, '', True), [])
        self.assertEqual(self.nodes._ideogram_exact_text_reasons('natural language', 'CLOSED', False), [])

    def test_sourcefree_one_model_authored_correction_is_seeded_bounded_and_visible(self):
        metrics = {'calls': []}
        token = self.nodes._CURRENT_DIRECTOR_RUNTIME.set(metrics)
        try:
            result = self.run_packet([self.missing(), self.packet()])
        finally:
            self.nodes._CURRENT_DIRECTOR_RUNTIME.reset(token)
        metadata = result[-1]
        self.assertTrue(metadata['ready_for_generation'], metadata)
        self.assertTrue(metadata['ideogram_copy_repair']['attempted'])
        self.assertTrue(metadata['ideogram_copy_repair']['accepted'])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual([c['options'].stage for c in self.calls], ['director', 'target_repair_1'])
        self.assertEqual([c['options'].seed for c in self.calls], [726413, 726414])
        self.assertEqual([c['tokens'] for c in self.calls], [1280, 1280])
        self.assertEqual([c['options'].call_budget.max_calls for c in self.calls], [2, 2])
        self.assertIs(self.calls[0]['options'].call_budget, self.calls[1]['options'].call_budget)
        self.assertFalse(self.calls[1]['options'].enable_telemetry)
        self.assertEqual([c['stage'] for c in metrics['calls']], ['director', 'target_repair_1'])
        diagnostic = self.nodes._director_runtime_diagnostics(metrics, metadata['grounding_guard'])
        self.assertEqual(diagnostic['model_call_count'], 2)
        self.assertEqual(diagnostic['target_repair_attempt_count'], 1)
        for text in (self.context().user_prompt, 'CLOSED', 'rejected_caption', 'Replace textless typography placeholders', 'genuine nontext objects'):
            self.assertIn(text, self.calls[1]['prompt'])
        self.assertIn('checkpoint_defaults', json.dumps(metadata['grounding_guard']))

    def test_valid_first_packet_needs_no_correction(self):
        result = self.run_packet([self.packet()])
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(result[-1]['ready_for_generation'])
        self.assertFalse(result[-1]['ideogram_copy_repair']['attempted'])

    def test_invalid_correction_never_retries_again_or_becomes_cacheable(self):
        initial = self.missing()
        rejected = self.packet(self.caption(('WRONG',)))
        result = self.run_packet([initial, rejected])
        self.assertEqual(len(self.calls), 2)
        metadata = result[-1]
        self.assertFalse(metadata['ready_for_generation'])
        self.assertFalse(metadata['ideogram_copy_repair']['accepted'])
        self.assertIn('ideogram_exact_text_mismatch', metadata['blocked_reasons'])
        self.assertEqual(result[0]['ideogram_prompt'], initial['ideogram_prompt'])
        self.assertEqual(result[1], json.dumps(initial))
        self.assertEqual(metadata['ideogram_copy_repair']['raw_response'], json.dumps(rejected))
        cache = self.nodes._director_cache_eligibility(result[0], metadata, {}, self.target(), self.nodes.normalize_grounding_guard_config({'mode': 'strict'}))
        self.assertEqual(cache, (False, 'packet_not_ready'))
        routed = self.nodes.DiffusionGemmaJSONSplitter().split(json.dumps(result[0]), self.context(), self.target())
        self.assertEqual(routed[1], '')
        self.assertFalse(routed[12])

    def test_raw_correction_copy_can_match_but_changed_normalized_copy_still_blocks(self):
        corrected = self.caption(('ALBA', 'BOTANICAL'))
        corrected['compositional_deconstruction']['elements'][0]['type'] = 'obj'
        self.assertEqual(self.nodes._ideogram_exact_text_reasons(corrected, 'ALBA BOTANICAL', True), [])
        result = self.run_packet([self.missing(), self.packet(corrected)], target=self.target('ALBA BOTANICAL'))
        self.assertTrue(result[-1]['ideogram_copy_repair']['accepted'])
        self.assertFalse(result[-1]['ready_for_generation'])
        self.assertIn('ideogram_exact_text_mismatch', result[-1]['blocked_reasons'])
        routed = self.nodes.DiffusionGemmaJSONSplitter().split(json.dumps(result[0]), self.context(), self.target('ALBA BOTANICAL'))
        self.assertEqual(routed[1], '')

    def test_recorded_quote_body_is_replaced_only_by_the_mock_model_response(self):
        approved = 'This editing app makes gen AI easier than ever - News Man'
        corrected = self.packet(self.caption(('This editing app makes gen AI easier than ever', '- News Man')))
        result = self.run_packet([self.archived('quote_726413'), corrected], target=self.target(approved))
        self.assertTrue(result[-1]['ready_for_generation'])
        self.assertEqual(result[0]['ideogram_prompt'], corrected['ideogram_prompt'])
        self.assertEqual(result[1], json.dumps(corrected))

    def test_nonjson_correction_is_blocked_with_no_third_attempt(self):
        result = self.run_packet([self.missing(), 'CLOSED'])
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(result[-1]['ready_for_generation'])
        self.assertFalse(result[-1]['ideogram_copy_repair']['accepted'])
        self.assertEqual(result[-1]['ideogram_copy_repair']['candidate_reasons'], ['ideogram_caption_invalid'])

    def test_invalid_raw_correction_does_not_pass_via_template_repair(self):
        incomplete = self.packet()
        del incomplete['ideogram_prompt']['compositional_deconstruction']['elements'][0]['text']
        result = self.run_packet([self.missing(), incomplete])
        self.assertFalse(result[-1]['ideogram_copy_repair']['accepted'])
        self.assertFalse(result[-1]['ready_for_generation'])

    def test_shared_budget_and_override_prevent_extra_model_calls(self):
        for budget, override in [(self.nodes.BackendCallBudget(max_calls=4, attempted_calls=3), None),
                                 (self.nodes.BackendCallBudget(max_calls=4), 0)]:
            options = self.nodes.BackendRunOptions(seed=726413, call_budget=budget, stage='compiler')
            result = self.run_packet([self.missing()], legacy=True, backend_options=options, backend_results=[],
                                     max_refinement_attempts_override=override)
            self.assertEqual(len(self.calls), 1)
            self.assertFalse(result[-1]['ready_for_generation'])
            self.assertFalse(result[-1]['ideogram_copy_repair']['attempted'])
            self.assertEqual(result[-1]['ideogram_copy_repair']['skipped_reason'], 'target_repair_budget_exhausted')

    def test_existing_grounded_ledger_and_shared_options_are_forwarded_unchanged(self):
        budget = self.nodes.BackendCallBudget(max_calls=4, attempted_calls=2)
        options = self.nodes.BackendRunOptions(seed=500, call_budget=budget, stage='compiler')
        ledger = '{"evidence_report_id":"verified-only","observed_facts":[{"fact_id":"leaf-1","claim":"A real leaf"}]}'
        result = self.run_packet([self.missing(), self.packet()], legacy=True, backend_options=options,
                                 backend_results=[], max_refinement_attempts_override=1, refinement_evidence_context=ledger)
        self.assertTrue(result[-1]['ideogram_copy_repair']['accepted'])
        self.assertEqual(budget.attempted_calls, 4)
        self.assertEqual([c['options'].seed for c in self.calls], [502, 503])
        self.assertIn(ledger, self.calls[1]['prompt'])
        self.assertEqual(self.calls[0]['media'], self.calls[1]['media'])

    def test_cancellation_before_correction_prevents_second_call(self):
        class Interrupted(RuntimeError):
            pass
        interruption = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: (_ for _ in ()).throw(Interrupted('cancelled')))
        with patch.dict(sys.modules, {'comfy.model_management': interruption}):
            with self.assertRaises(Interrupted):
                self.run_packet([self.missing(), self.packet()])
        self.assertEqual(len(self.calls), 1)

    def test_legacy_dispatch_for_other_targets_optional_copy_and_nonjson_is_preserved(self):
        # The ordinary MiniMax H3 path dispatches to native bounded authoring;
        # this test is specifically for targets that still use the legacy route.
        for target in (self.nodes.TargetProfileConfig(target_profile='ltx'),
                       self.target(''), self.nodes.TargetProfileConfig(target_profile='ideogram4', ideogram_exact_text='CLOSED', ideogram_json_output=False)):
            packet = self.packet()
            with patch.object(self.nodes, '_run_generation_packet_legacy', return_value=(packet, '', '', '', True, '', packet['metadata'])) as legacy, patch.object(self.nodes, '_maybe_unload'):
                self.nodes._run_generation_packet(self.runtime(), self.context(), target, grounding_guard_config={'mode': 'off'})
            self.assertIsNone(legacy.call_args.kwargs.get('backend_options'))


if __name__ == '__main__':
    unittest.main()
