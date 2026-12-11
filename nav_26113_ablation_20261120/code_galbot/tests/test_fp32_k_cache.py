"""Original tiny Phi/Bunny CPU contracts for opt-in FP32 key storage.

Torch 2.0 CPU does not implement FP16 Linear: full models use FP32/BF16;
FP16 cache widening itself is checked exactly, without CUDA or model downloads.
"""
import gc
import types
import unittest
import weakref

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import test_fixed_kv_cache as original_tests
from spatialvln.attention import (enable_flash_safe, fixed_kv_cache_context,
                                  fixed_kv_cache_from_legacy, generation_memory_context)


class FP32KeyCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_tests.FixedKVTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        original_tests.FixedKVTests.tearDownClass.__func__(cls)

    make_model = original_tests.FixedKVTests.model
    kwargs = staticmethod(original_tests.FixedKVTests.kwargs)
    forward = staticmethod(original_tests.FixedKVTests.forward)

    def model(self, dtype=torch.float32, vision=False):
        result = self.make_model(vision=vision).to(dtype=dtype)
        enable_flash_safe(result, phi=True, vision=vision, prefill_only=True)
        return result

    def test_original_phi_prefill_logits_decode_logits_and_kv_match_exactly(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = self.model(dtype)
            for batch, prefix in ((1, 3), (2, 7), (4, 17)):
                ids = torch.arange(prefix).remainder(28).add(1).repeat(batch, 1)
                kwargs = self.kwargs(ids)
                with self.subTest(dtype=dtype, batch=batch, prefix=prefix), torch.inference_mode():
                    reference, past, tokens = [], None, []
                    for step in range(4):
                        result = self.forward(model, ids if step == 0 else tokens[-1],
                                              torch.ones(batch, prefix+step), past)
                        reference.append((result.logits.clone(),
                                          tuple((k.clone(), v.clone()) for k, v in result.past_key_values)))
                        tokens.append(result.logits[:, -1:].argmax(-1))
                        past = result.past_key_values
                    for fp32_keys in (False, True):
                        with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=fp32_keys):
                            past = None
                            for step, (logits, kv) in enumerate(reference):
                                result = self.forward(model, ids if step == 0 else tokens[step-1],
                                                      torch.ones(batch, prefix+step), past)
                                torch.testing.assert_close(result.logits, logits, rtol=0, atol=0)
                                self.assertTrue(torch.equal(result.logits[:, -1:].argmax(-1), tokens[step]))
                                cache = result.past_key_values
                                self.assertEqual(cache.seen_tokens, prefix+step)
                                self.assertEqual(cache.lengths, [prefix+step]*2)
                                self.assertIs(result['past_key_values'], cache)
                                for (key, value), (original_key, original_value) in zip(cache, kv):
                                    self.assertEqual(key.dtype, torch.float32 if fp32_keys else dtype)
                                    self.assertEqual(value.dtype, dtype)
                                    self.assertTrue(torch.equal(key, original_key.float() if fp32_keys else original_key))
                                    self.assertTrue(torch.equal(value, original_value))
                                    if fp32_keys:
                                        self.assertIs(key.to(torch.float32), key)
                                past = cache
                    restored = self.forward(model, ids, torch.ones_like(ids))
                    self.assertIsInstance(restored.past_key_values, tuple)
                    self.assertTrue(all(k.dtype == dtype and v.dtype == dtype for k, v in restored.past_key_values))

    def test_fp16_and_bf16_storage_widens_only_original_keys_and_reuses_buffers(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                original = tuple((torch.randn(2, 2, 5, 8).to(dtype),
                                  torch.randn(2, 2, 5, 8).to(dtype)) for _ in range(2))
                reference = tuple((k.float().clone(), v.clone()) for k, v in original)
                refs = [weakref.ref(t) for pair in original for t in pair]
                stats = {}
                cache = fixed_kv_cache_from_legacy(original, 3, fp32_keys=True, stats=stats)
                del original
                gc.collect()
                self.assertTrue(all(ref() is None for ref in refs))
                self.assertEqual(cache.input_dtype, dtype)
                self.assertTrue(cache.fp32_keys)
                pointers = [t.data_ptr() for t in cache.key_buffers+cache.value_buffers]
                for layer, (key, value) in enumerate(reference):
                    self.assertTrue(torch.equal(cache[layer][0], key))
                    self.assertTrue(torch.equal(cache[layer][1], value))
                for step in range(3):
                    for layer in range(2):
                        key = torch.randn(2, 2, 1, 8).to(dtype)
                        value = torch.randn(2, 2, 1, 8).to(dtype)
                        actual_key, actual_value = cache.update(key, value, layer)
                        self.assertTrue(torch.equal(actual_key[:, :, -1:, :], key.float()))
                        self.assertTrue(torch.equal(actual_value[:, :, -1:, :], value))
                        self.assertEqual(actual_value.dtype, dtype)
                self.assertEqual(pointers, [t.data_ptr() for t in cache.key_buffers+cache.value_buffers])
                self.assertEqual(cache[-1][-1].shape[-2], 8)
                self.assertEqual(stats['fp32_key_generations'], 1)
                self.assertEqual(stats['fp32_key_prefix_elements'], 2*2*2*5*8)
                self.assertEqual(stats['fp32_key_decode_elements'], 3*2*2*2*1*8)
                self.assertEqual(stats['fp32_key_bytes_allocated'], 2*2*2*8*8*4)
                self.assertEqual(stats['reserved_bytes_allocated'], 2*2*2*8*8*6)

    def test_future_nan_slots_never_reach_original_attention(self):
        model = self.model(torch.bfloat16)
        ids = torch.tensor([[1, 2, 3], [3, 4, 5]])
        with torch.inference_mode():
            reference = self.forward(model, ids, torch.ones_like(ids))
            cache = fixed_kv_cache_from_legacy(reference.past_key_values, 3, fp32_keys=True)
            for buffer in cache.key_buffers+cache.value_buffers:
                buffer[:, :, 3:, :].fill_(float('nan'))
            for step in range(1, 4):
                token = torch.full((2, 1), step+6)
                mask = torch.ones(2, 3+step)
                reference = self.forward(model, token, mask, reference.past_key_values)
                result = self.forward(model, token, mask, cache)
                self.assertTrue(torch.isfinite(result.logits).all())
                torch.testing.assert_close(result.logits, reference.logits, rtol=0, atol=0)
                self.assertEqual(cache.get_usable_length(1), 3+step)

    def test_bunny_rgbd_and_generation_memory_compose_with_fp32_keys(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = self.model(dtype, vision=True)
            ids = torch.tensor([[1, -201, -202, 2, 3]])
            kwargs = self.kwargs(ids, images=torch.randn(2, 3, 27, 27).to(dtype), max_new_tokens=3)
            vision_forward = model.get_vision_tower().forward
            with self.subTest(dtype=dtype), torch.inference_mode():
                with generation_memory_context(model, kwargs, enabled=True):
                    with fixed_kv_cache_context(model, kwargs, enabled=True):
                        reference = model.generate(ids, **kwargs)
                with generation_memory_context(model, kwargs, enabled=True):
                    with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                        actual = model.generate(ids, **kwargs)
                self.assertTrue(torch.equal(actual, reference))
                self.assertEqual(model.get_vision_tower().forward, vision_forward)
                self.assertFalse(model._forward_pre_hooks)
                self.assertFalse(model._forward_hooks)
                self.assertFalse(model.lm_head._forward_pre_hooks)
                self.assertEqual(model._fixed_kv_stats['fp32_key_generations'], 1)

    def test_left_padding_positions_eos_and_full_ninety_token_cap(self):
        class ForcedTokens(LogitsProcessor):
            def __init__(self, eos):
                self.step, self.eos = 0, eos
            def __call__(self, input_ids, scores):
                output = torch.full_like(scores, float('-inf'))
                output[0, 31 if self.eos else 6] = 0
                output[1, 31 if self.eos and self.step == 2 else 7] = 0
                self.step += 1
                return output
        for dtype in (torch.float32, torch.bfloat16):
            model = self.model(dtype)
            ids = torch.tensor([[0, 0, 1, 2, 3], [1, 4, 5, 6, 7]])
            for eos in (True, False):
                kwargs = self.kwargs(ids, attention_mask=ids.ne(0).long(), max_new_tokens=90,
                                     logits_processor=LogitsProcessorList([ForcedTokens(eos)]))
                with self.subTest(dtype=dtype, eos=eos), torch.inference_mode():
                    reference = model.generate(ids, **kwargs)
                    kwargs['logits_processor'] = LogitsProcessorList([ForcedTokens(eos)])
                    with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                        actual = model.generate(ids, **kwargs)
                    self.assertTrue(torch.equal(actual, reference))
                    self.assertEqual(actual.shape[1], 8 if eos else 95)
                    if eos:
                        self.assertEqual(actual[0, -3:].tolist(), [31, 0, 0])

    def test_wrong_backend_or_mutated_forward_is_rejected_before_generation(self):
        ids = torch.tensor([[1, 2, 3]])
        kwargs = self.kwargs(ids)
        with torch.inference_mode():
            eager = self.make_model()
            full_flash = self.make_model()
            enable_flash_safe(full_flash, phi=True, vision=False, prefill_only=False)
            for model in (eager, full_flash):
                with self.assertRaisesRegex(RuntimeError, 'original Phi eager decode'):
                    with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                        self.fail('Unsupported backend entered')
                self.assertFalse(model._forward_pre_hooks)
            model = self.model()
            with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                attention = model.model.layers[0].self_attn
                saved = attention.forward
                attention.forward = types.MethodType(lambda self, *a, **k: None, attention)
                try:
                    with self.assertRaisesRegex(RuntimeError, 'original Phi eager decode'):
                        model.generate(ids, **kwargs)
                    self.assertNotIn('prefill_conversions', model._fixed_kv_stats)
                finally:
                    attention.forward = saved
            self.assertFalse(model._forward_hooks)

    def test_flags_disabled_context_and_input_dtype_contract_fail_closed(self):
        ids = torch.tensor([[1, 2, 3]])
        model = self.model()
        with torch.inference_mode():
            for flag in (1, '1', None, 0):
                with self.subTest(flag=flag), self.assertRaises(TypeError):
                    with fixed_kv_cache_context(model, self.kwargs(ids), enabled=True, fp32_keys=flag):
                        self.fail('Invalid flag entered')
            with self.assertRaisesRegex(RuntimeError, 'enabled fixed KV'):
                with fixed_kv_cache_context(model, self.kwargs(ids), fp32_keys=True):
                    self.fail('FP32 keys without fixed KV entered')
            original = tuple((torch.zeros(1, 2, 3, 8).half(), torch.zeros(1, 2, 3, 8).half()) for _ in range(2))
            with self.assertRaises(TypeError):
                fixed_kv_cache_from_legacy(original, 2, fp32_keys=1)
            cache = fixed_kv_cache_from_legacy(original, 2, fp32_keys=True)
            for key, value, layer in ((torch.ones(1, 2, 1, 8), torch.ones(1, 2, 1, 8).half(), 0),
                                      (torch.ones(1, 2, 1, 8).half(), torch.ones(1, 2, 1, 8).half(), 1)):
                with self.assertRaises(RuntimeError):
                    cache.update(key, value, layer)
                self.assertEqual(cache.lengths, [3, 3])
            with self.assertRaisesRegex(RuntimeError, 'reordering'):
                cache.reorder_cache(torch.tensor([0]))

    def test_capacity_and_processor_failures_restore_context_and_next_generation(self):
        class FailingProcessor(LogitsProcessor):
            def __call__(self, *args):
                raise ValueError('synthetic FP32 cache interruption')
        model = self.model(torch.bfloat16)
        ids = torch.tensor([[1, 2, 3]])
        kwargs = self.kwargs(ids, max_new_tokens=1)
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, 'capacity exhausted'):
                with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                    cache = self.forward(model, ids, torch.ones_like(ids)).past_key_values
                    self.forward(model, ids[:, :1], torch.ones(1, 4), cache)
                    self.forward(model, ids[:, :1], torch.ones(1, 5), cache)
            self.assertEqual(cache.lengths, [4, 4])
            self.assertEqual(cache.seen_tokens, 4)
            self.assertFalse(model._fixed_kv_context_active)
            failing = dict(kwargs, logits_processor=LogitsProcessorList([FailingProcessor()]))
            with self.assertRaisesRegex(ValueError, 'synthetic FP32 cache'):
                with fixed_kv_cache_context(model, failing, enabled=True, fp32_keys=True):
                    model.generate(ids, **failing)
            self.assertFalse(model._forward_pre_hooks)
            self.assertFalse(model._forward_hooks)
            self.assertFalse(model._fixed_kv_context_active)
            reference = model.generate(ids, **kwargs)
            with fixed_kv_cache_context(model, kwargs, enabled=True, fp32_keys=True):
                actual = model.generate(ids, **kwargs)
            self.assertTrue(torch.equal(actual, reference))
            self.assertEqual(model._fixed_kv_stats['fp32_key_generations'], 3)
            self.assertEqual(model._fixed_kv_stats['capacity_failures'], 1)


if __name__ == '__main__':
    unittest.main()
