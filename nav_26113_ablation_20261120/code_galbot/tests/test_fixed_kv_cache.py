"""Original tiny Phi/Bunny CPU checks; no released weights, GPU or provider."""
import gc
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.cache_utils import Cache, DynamicCache

from spatialvln.attention import (fixed_kv_cache_context, fixed_kv_cache_from_legacy,
                                  generation_memory_context)


class FixedKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path('/raid/data/lu_ckpt/spatialvln/models/SpatialBot-3B')
        if not (source/'modeling_bunny_phi.py').exists():
            raise unittest.SkipTest('Original architecture source unavailable')
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls.model_class = get_class_from_dynamic_module('modeling_bunny_phi.BunnyPhiForCausalLM',
                                                       str(source), local_files_only=True)
        cls.original = sys.modules[cls.model_class.__module__]
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'threads'):
            torch.set_num_threads(cls.threads)

    def model(self, vision=False):
        torch.manual_seed(41)
        m = self.original
        config = m.BunnyPhiConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
            max_position_embeddings=2048, partial_rotary_factor=.5,
            pad_token_id=0, eos_token_id=31, bos_token_id=1)
        model = self.model_class(config)
        if vision:
            tower = m.SigLipVisionTower.__new__(m.SigLipVisionTower)
            torch.nn.Module.__init__(tower)
            tower.config = m.SigLipVisionConfig(hidden_size=8, intermediate_size=16,
                num_hidden_layers=2, num_attention_heads=2, image_size=27, patch_size=1)
            tower.vision_tower = m.SigLipVisionModel(tower.config)
            tower.vision_tower.vision_model.head = torch.nn.Identity()
            tower.is_loaded = True
            model.model.vision_tower = tower
            model.model.mm_projector = torch.nn.Linear(8, 16)
        return model.eval()

    @staticmethod
    def kwargs(ids, **extra):
        result = dict(attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=4,
            use_cache=True, num_beams=1, num_return_sequences=1, output_attentions=False,
            output_hidden_states=False, return_dict_in_generate=False, pad_token_id=0)
        result.update(extra)
        return result

    @staticmethod
    def forward(model, ids, mask, cache=None):
        return model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True,
                     output_attentions=False, output_hidden_states=False, return_dict=True)

    def test_real_phi_logits_and_every_kv_prefix_match_for_different_batches_and_lengths(self):
        model = self.model()
        for batch, prefix in ((1, 3), (2, 7), (4, 17)):
            ids = torch.arange(prefix).remainder(28).add(1).repeat(batch, 1)
            mask = torch.ones_like(ids)
            with self.subTest(batch=batch, prefix=prefix), torch.inference_mode():
                expected, tokens, past = [], [], None
                for step in range(4):
                    current = ids if step == 0 else tokens[-1]
                    result = self.forward(model, current, mask if step == 0 else torch.ones(batch, prefix+step), past)
                    expected.append((result.logits.clone(), tuple((k.clone(), v.clone()) for k, v in result.past_key_values)))
                    tokens.append(result.logits[:, -1:].argmax(-1))
                    past = result.past_key_values
                past = None
                with fixed_kv_cache_context(model, self.kwargs(ids), enabled=True):
                    for step, (logits, reference_kv) in enumerate(expected):
                        current = ids if step == 0 else tokens[step-1]
                        result = self.forward(model, current, mask if step == 0 else torch.ones(batch, prefix+step), past)
                        self.assertIsInstance(result.past_key_values, Cache)
                        self.assertIs(result['past_key_values'], result.past_key_values)
                        torch.testing.assert_close(result.logits, logits, rtol=1e-5, atol=1e-7)
                        self.assertTrue(torch.equal(result.logits[:, -1:].argmax(-1), tokens[step]))
                        if step == 0:
                            self.assertTrue(torch.equal(result.logits, logits), 'Prefill arithmetic changed')
                        self.assertEqual(result.past_key_values.get_seq_length(), prefix+step)
                        self.assertEqual(result.past_key_values.seen_tokens, prefix+step)
                        for actual, original in zip(result.past_key_values, reference_kv):
                            for left, right in zip(actual, original):
                                torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
                        past = result.past_key_values
                self.assertIsInstance(self.forward(model, ids, mask).past_key_values, tuple)

    def test_unused_future_slots_cannot_affect_attention_or_bunny_legacy_indexing(self):
        model = self.model()
        ids = torch.tensor([[1, 2, 3], [1, 4, 5]])
        with torch.inference_mode():
            prefill = self.forward(model, ids, torch.ones_like(ids))
            cache = fixed_kv_cache_from_legacy(prefill.past_key_values, 4)
            for key, value in zip(cache.key_buffers, cache.value_buffers):
                key[:, :, 3:, :].fill_(float('nan'))
                value[:, :, 3:, :].fill_(float('nan'))
            self.assertEqual(cache[-1][-1].shape[-2], 3)
            self.assertIsNone(cache.get_max_length())
            self.assertEqual(cache.get_usable_length(1), 3)
            for step in range(1, 4):
                token = torch.full((2, 1), 6+step)
                mask = torch.ones(2, 3+step)
                baseline = self.forward(model, token, mask, prefill.past_key_values)
                actual = self.forward(model, token, mask, cache)
                torch.testing.assert_close(actual.logits, baseline.logits, rtol=1e-5, atol=1e-7)
                self.assertTrue(torch.isfinite(actual.logits).all())
                self.assertEqual(cache[-1][-1].shape[-2], 3+step)
                self.assertTrue(all(k.shape[-2] == 3+step for k, v in cache.to_legacy_cache()))
                prefill = baseline

    def test_padding_mask_and_positions_remain_respected(self):
        model = self.model()
        ids = torch.tensor([[0, 0, 1, 2, 3], [1, 4, 5, 6, 7]])
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        kwargs = self.kwargs(ids, attention_mask=mask)
        with torch.inference_mode():
            baseline = model.generate(ids, **kwargs)
            with fixed_kv_cache_context(model, kwargs, enabled=True):
                optimized = model.generate(ids, **kwargs)
        self.assertTrue(torch.equal(baseline, optimized))

    def test_original_bunny_rgbd_generate_and_memory_context_compose_without_mutation(self):
        model = self.model(vision=True)
        ids = torch.tensor([[1, -201, -202, 2, 3]])
        kwargs = self.kwargs(ids, images=torch.randn(2, 3, 27, 27), max_new_tokens=3)
        original_vision = model.get_vision_tower().forward
        with torch.inference_mode():
            baseline = model.generate(ids, **kwargs)
            with generation_memory_context(model, kwargs, enabled=True):
                with fixed_kv_cache_context(model, kwargs, enabled=True):
                    optimized = model.generate(ids, **kwargs)
            restored = model.generate(ids, **kwargs)
        self.assertTrue(torch.equal(baseline, optimized))
        self.assertTrue(torch.equal(baseline, restored))
        self.assertEqual(model.get_vision_tower().forward, original_vision)
        self.assertFalse(model._forward_hooks)
        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(model.lm_head._forward_pre_hooks)
        self.assertEqual(model._fixed_kv_stats['prefill_conversions'], 1)
        self.assertEqual(model._fixed_kv_stats['layer_updates'], 2*model._fixed_kv_stats['decode_tokens'])

    def test_original_greedy_eos_and_ninety_token_cap_are_unchanged(self):
        model = self.model()
        ids = torch.tensor([[1, 2], [3, 4]])
        class ForcedTokens(LogitsProcessor):
            def __init__(self, eos):
                self.step, self.eos = 0, eos
            def __call__(self, input_ids, scores):
                scores = torch.full_like(scores, float('-inf'))
                scores[0, 31 if self.eos else 6] = 0
                scores[1, 31 if self.eos and self.step == 2 else 7] = 0
                self.step += 1
                return scores
        for eos in (True, False):
            kwargs = self.kwargs(ids, max_new_tokens=90,
                                 logits_processor=LogitsProcessorList([ForcedTokens(eos)]))
            with self.subTest(eos=eos), torch.inference_mode():
                baseline = model.generate(ids, **kwargs)
                kwargs['logits_processor'] = LogitsProcessorList([ForcedTokens(eos)])
                with fixed_kv_cache_context(model, kwargs, enabled=True):
                    optimized = model.generate(ids, **kwargs)
            self.assertTrue(torch.equal(baseline, optimized))
            self.assertEqual(optimized.shape[1], 5 if eos else 92)
            if eos:
                self.assertEqual(optimized[0, -3:].tolist(), [31, 0, 0])

    def test_cache_retains_no_original_prefill_tensors_and_storage_is_reused(self):
        with torch.inference_mode():
            original = tuple((torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8)) for _ in range(2))
            references = [weakref.ref(t) for pair in original for t in pair]
            cache = fixed_kv_cache_from_legacy(original, 3)
            del original
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))
            pointers = [tensor.data_ptr() for tensor in cache.key_buffers+cache.value_buffers]
            for step in range(3):
                for layer in range(2):
                    cache.update(torch.randn(2, 2, 1, 8), torch.randn(2, 2, 1, 8), layer)
            self.assertEqual(pointers, [tensor.data_ptr() for tensor in cache.key_buffers+cache.value_buffers])
            before = [tensor.clone() for tensor in cache.key_buffers+cache.value_buffers]
            with self.assertRaisesRegex(RuntimeError, 'capacity exhausted'):
                cache.update(torch.ones(2, 2, 1, 8), torch.ones(2, 2, 1, 8), 0)
            self.assertEqual(cache.lengths, [8, 8])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, cache.key_buffers+cache.value_buffers)))

    def test_unsupported_update_shapes_order_and_reordering_fail_before_write(self):
        with torch.inference_mode():
            cache = fixed_kv_cache_from_legacy(tuple((torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8))
                                                    for _ in range(2)), 2)
            for key, value, index in ((torch.ones(1, 2, 1, 8), torch.ones(1, 2, 1, 8), 1),
                                      (torch.ones(1, 2, 2, 8), torch.ones(1, 2, 2, 8), 0),
                                      (torch.ones(1, 2, 1, 8).double(), torch.ones(1, 2, 1, 8).double(), 0)):
                with self.assertRaises(RuntimeError):
                    cache.update(key, value, index)
                self.assertEqual(cache.lengths, [3, 3])
            with self.assertRaisesRegex(RuntimeError, 'reordering'):
                cache.reorder_cache(torch.tensor([0]))

    def test_unsupported_generation_and_forward_contracts_fail_closed_and_hooks_restore(self):
        model = self.model()
        ids = torch.tensor([[1, 2, 3]])
        kwargs = self.kwargs(ids)
        original_constructor = DynamicCache.from_legacy_cache.__func__
        with torch.inference_mode():
            for change in ({'num_beams': 2}, {'do_sample': True}, {'use_cache': False},
                           {'max_new_tokens': 91}, {'past_key_values': ()}, {'temperature': .3}):
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'known greedy'):
                    with fixed_kv_cache_context(model, dict(kwargs, **change), enabled=True):
                        self.fail('Unsupported context entered')
            with fixed_kv_cache_context(model, kwargs, enabled=True):
                with self.assertRaisesRegex(RuntimeError, 'cannot overlap'):
                    with fixed_kv_cache_context(model, kwargs, enabled=True):
                        self.fail('Nested context entered')
                with self.assertRaisesRegex(RuntimeError, 'escaped'):
                    model(input_ids=ids, labels=ids, use_cache=True, output_attentions=False,
                          output_hidden_states=False, return_dict=True)
        self.assertFalse(model._forward_hooks)
        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(model._fixed_kv_context_active)
        self.assertIs(DynamicCache.from_legacy_cache.__func__, original_constructor)
        with self.assertRaisesRegex(RuntimeError, 'known greedy'):
            with fixed_kv_cache_context(model, kwargs, enabled=True):
                self.fail('Gradient-enabled context entered')

    def test_generation_failure_restores_context_and_next_generation_starts_fresh(self):
        model = self.model()
        ids = torch.tensor([[1, 2, 3]])
        kwargs = self.kwargs(ids)
        class FailingProcessor(LogitsProcessor):
            def __call__(self, *args):
                raise ValueError('synthetic generation interruption')
        failing = dict(kwargs, logits_processor=LogitsProcessorList([FailingProcessor()]))
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, 'synthetic generation'):
                with fixed_kv_cache_context(model, failing, enabled=True):
                    model.generate(ids, **failing)
            self.assertFalse(model._fixed_kv_context_active)
            self.assertFalse(model._forward_hooks)
            baseline = model.generate(ids, **kwargs)
            with fixed_kv_cache_context(model, kwargs, enabled=True):
                optimized = model.generate(ids, **kwargs)
        self.assertTrue(torch.equal(baseline, optimized))
        self.assertEqual(model._fixed_kv_stats['prefill_conversions'], 2)

    def test_capacity_failure_restores_context_without_changing_original_forward(self):
        model = self.model()
        ids = torch.tensor([[1, 2, 3]])
        kwargs = self.kwargs(ids, max_new_tokens=1)
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, 'capacity exhausted'):
                with fixed_kv_cache_context(model, kwargs, enabled=True):
                    result = self.forward(model, ids, torch.ones_like(ids))
                    cache = result.past_key_values
                    self.forward(model, ids[:, :1], torch.ones(1, 4), cache)
                    self.forward(model, ids[:, :1], torch.ones(1, 5), cache)
            self.assertEqual(cache.lengths, [4, 4])
            self.assertEqual(cache.seen_tokens, 4)
            self.assertEqual(model._fixed_kv_stats['capacity_failures'], 1)
            self.assertFalse(model._fixed_kv_context_active)
            self.assertFalse(model._forward_hooks)
            self.assertFalse(model._forward_pre_hooks)
            self.assertIsInstance(self.forward(model, ids, torch.ones_like(ids)).past_key_values, tuple)

    def test_half_precision_storage_keeps_original_values_without_float_cache(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                original = tuple((torch.randn(2, 2, 5, 8).to(dtype),
                                  torch.randn(2, 2, 5, 8).to(dtype)) for _ in range(2))
                cache = fixed_kv_cache_from_legacy(original, 2)
                for layer, pair in enumerate(original):
                    key, value = torch.randn(2, 2, 1, 8).to(dtype), torch.randn(2, 2, 1, 8).to(dtype)
                    result = cache.update(key, value, layer)
                    self.assertTrue(torch.equal(result[0], torch.cat((pair[0], key), dim=2)))
                    self.assertTrue(torch.equal(result[1], torch.cat((pair[1], value), dim=2)))
                self.assertTrue(all(t.dtype == dtype for t in cache.key_buffers+cache.value_buffers))


class DescriptorFixedKVIdentityTests(unittest.TestCase):
    def test_opt_in_flag_is_validated_and_separates_evidence_cache_identity(self):
        from spatialvln import perception
        from PIL import Image
        architecture = ModuleType('synthetic_fixed_kv_architecture')
        tower = SimpleNamespace(load_model=lambda: None, to=lambda **unused: None)
        model = SimpleNamespace(get_vision_tower=lambda: tower)
        model.eval = lambda: model
        model.to = lambda *unused: model
        architecture.Model = type('Model', (), {
            '__module__': architecture.__name__,
            'from_pretrained': staticmethod(lambda *args, **kwargs: (model, {}))})
        transformers = ModuleType('transformers')
        transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace())
        transformers.AutoTokenizer = SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(eos_token='<eos>'))
        dynamic = ModuleType('transformers.dynamic_module_utils')
        dynamic.get_class_from_dynamic_module = lambda *args, **kwargs: architecture.Model
        modules = {'torch': SimpleNamespace(float16='cpu-test-fp16'), 'transformers': transformers,
                   'transformers.dynamic_module_utils': dynamic, architecture.__name__: architecture}
        options = dict(model_path='/synthetic/SpatialBot', device='cpu', batch_size=12,
                       attention_backend='eager', inference_optimizations=True)
        with patch.dict('sys.modules', modules), patch.object(perception, '_check_checkpoint'), \
                patch.object(perception, 'checkpoint_identity', return_value='same-checkpoint'), \
                patch.dict(os.environ, {}, clear=True):
            default = perception.SpatialBotDescriptor(**options)
            self.assertFalse(default.fixed_kv_cache)
            self.assertTrue(default.identity.endswith(':generation_memory_v1'))
            os.environ['SPATIALVLN_FIXED_KV_CACHE'] = '1'
            enabled = perception.SpatialBotDescriptor(**options)
            self.assertTrue(enabled.fixed_kv_cache)
            self.assertEqual(enabled.identity, default.identity+':fixed_kv_v1')
            explicit_off = perception.SpatialBotDescriptor(fixed_kv_cache=False, **options)
            self.assertEqual(explicit_off.identity, default.identity)
            os.environ['SPATIALVLN_FIXED_KV_CACHE'] = 'true'
            with self.assertRaisesRegex(ValueError, 'must be 0 or 1'):
                perception.SpatialBotDescriptor(**options)
            for invalid in (1, '1', [], 0):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(TypeError, 'boolean'):
                    perception.SpatialBotDescriptor(fixed_kv_cache=invalid, **options)
            image = Image.new('RGB', (2, 2))
            self.assertNotEqual(perception.EvidenceCache.key(default.identity, [image]),
                                perception.EvidenceCache.key(enabled.identity, [image]))


if __name__ == '__main__':
    unittest.main()
