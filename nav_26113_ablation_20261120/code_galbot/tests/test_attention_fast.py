"""Attention routing contracts; CPU stubs do not validate CUDA speed or captions."""
import math
import types
import unittest
from unittest import mock

import torch

from spatialvln import attention


# The production adapter resolves these helpers in the original model's module.
def apply_rotary_pos_emb(query, key, cos, sin, position_ids):
    return query, key


def repeat_kv(value, groups):
    assert groups == 1
    return value


class Rotary:
    dim = 4

    def __call__(self, value, seq_len):
        return None, None


class FakePhi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size, self.num_heads, self.head_dim = 16, 2, 8
        self.num_key_value_heads, self.num_key_value_groups = 2, 1
        self.layer_idx, self.qk_layernorm = 0, False
        self.q_proj = self.k_proj = self.v_proj = self.dense = torch.nn.Identity()
        self.rotary_emb = Rotary()
        self.original_calls = 0
        self.eval()

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False):
        self.original_calls += 1
        return hidden_states+10, None, past_key_value


class FakeVision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim, self.num_heads, self.head_dim = 16, 2, 8
        self.q_proj = self.k_proj = self.v_proj = self.out_proj = torch.nn.Identity()
        self.original_calls = 0
        self.eval()

    def forward(self, hidden_states, attention_mask=None, output_attentions=False):
        self.original_calls += 1
        return hidden_states+20, None


class FakeModel:
    def __init__(self):
        self.phi, self.vision = FakePhi(), FakeVision()
        self.model = types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=self.phi)])
        self.tower = types.SimpleNamespace(vision_tower=types.SimpleNamespace(
            vision_model=types.SimpleNamespace(encoder=types.SimpleNamespace(
                layers=[types.SimpleNamespace(self_attn=self.vision)]))))

    def get_vision_tower(self):
        return self.tower


class Cache:
    def __init__(self, batch, length):
        self.key = torch.zeros(batch, 2, length, 8)
        self.value = torch.zeros_like(self.key)
        self.updates = 0

    def get_usable_length(self, length, layer_idx):
        return self.key.shape[-2]

    def update(self, key, value, layer_idx, kwargs):
        self.updates += 1
        self.key = torch.cat((self.key, key), dim=-2)
        self.value = torch.cat((self.value, value), dim=-2)
        return self.key, self.value


def causal_mask(batch, length):
    mask = torch.zeros(batch, 1, length, length)
    return mask.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1),
                            torch.finfo(mask.dtype).min)


def cpu_sdpa(query, key, value, causal):
    return torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=causal)


class TestMaskRouting(unittest.TestCase):
    def test_causal_prefill_and_cached_decode_are_distinct(self):
        self.assertEqual(attention._classify_phi_mask(causal_mask(2, 7), 7, 7), "causal")
        self.assertEqual(attention._classify_phi_mask(torch.zeros(2, 1, 1, 7), 1, 7), "unmasked")
        self.assertEqual(attention._classify_phi_mask(None, 7, 7), "unmasked")

    def test_padding_partial_decode_and_arbitrary_bias_fall_back(self):
        padded = causal_mask(2, 7)
        padded[:, :, :, 0] = torch.finfo(padded.dtype).min
        self.assertIsNone(attention._classify_phi_mask(padded, 7, 7))
        self.assertIsNone(attention._classify_phi_mask(causal_mask(2, 7)[:, :, -2:], 2, 7))
        self.assertIsNone(attention._classify_phi_mask(torch.ones(2, 1, 7, 7)*-.1, 7, 7))
        self.assertIsNone(attention._classify_phi_mask(torch.zeros(2, 7), 7, 7))

    def test_mask_cache_invalidates_versioned_mutation(self):
        cache = attention._MaskModeCache()
        mask = causal_mask(2, 7)
        self.assertEqual(cache.classify(mask, 7, 7), "causal")
        mask[:, :, :, 0] = torch.finfo(mask.dtype).min
        self.assertIsNone(cache.classify(mask, 7, 7))

    def test_cpu_eligibility_does_not_touch_cuda(self):
        with mock.patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError("CUDA touched")):
            self.assertFalse(attention._flash_eligible(torch.zeros(2, 5, 16), 8))


class TestFlashSafeAdapter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261016)
        self.model = FakeModel()
        attention.enable_flash_safe(self.model)

    def test_cpu_and_requested_attention_return_original_shape_and_values(self):
        hidden = torch.randn(2, 5, 16)
        self.assertTrue(torch.equal(self.model.phi(hidden)[0], hidden+10))
        self.assertTrue(torch.equal(self.model.vision(hidden)[0], hidden+20))
        with mock.patch.object(attention, "_flash_eligible", return_value=True):
            self.assertTrue(torch.equal(self.model.phi(hidden, output_attentions=True)[0], hidden+10))
            self.assertTrue(torch.equal(self.model.vision(hidden, output_attentions=True)[0], hidden+20))

    def test_prefill_routes_causal_and_preserves_output_shape(self):
        hidden = torch.randn(2, 5, 16)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=cpu_sdpa) as call:
            output, weights, cache = self.model.phi(hidden, causal_mask(2, 5))
        self.assertEqual(tuple(output.shape), (2, 5, 16))
        self.assertIsNone(weights)
        self.assertIsNone(cache)
        self.assertTrue(call.call_args.kwargs["causal"])
        query = hidden.view(2, 5, 2, 8).transpose(1, 2)
        expected = attention._phi_eager_attention(query, query, query, causal_mask(2, 5))
        expected = expected.transpose(1, 2).reshape_as(hidden)
        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_decode_is_unmasked_and_updates_cache_once(self):
        hidden, past = torch.randn(2, 1, 16), Cache(2, 3)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=cpu_sdpa) as call:
            output, _, returned_cache = self.model.phi(hidden, torch.zeros(2, 1, 1, 4), past_key_value=past)
        self.assertFalse(call.call_args.kwargs["causal"])
        self.assertEqual(tuple(output.shape), (2, 1, 16))
        self.assertIs(returned_cache, past)
        self.assertEqual(past.updates, 1)

    def test_unsupported_kernel_after_cache_update_uses_original_arithmetic_once(self):
        hidden, past = torch.randn(2, 1, 16), Cache(2, 3)
        mask = torch.zeros(2, 1, 1, 4)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=RuntimeError("No available kernel. Aborting execution.")):
            output, _, returned_cache = self.model.phi(hidden, mask, past_key_value=past)
        query = hidden.view(2, 1, 2, 8).transpose(1, 2)
        expected = attention._phi_eager_attention(query, past.key, past.value, mask)
        self.assertTrue(torch.equal(output, expected.transpose(1, 2).reshape_as(hidden)))
        self.assertEqual(past.updates, 1)
        self.assertEqual(self.model.phi.original_calls, 0)
        self.assertTrue(self.model.phi._flash_safe_disabled)
        self.assertIs(returned_cache, past)

    def test_padding_falls_back_before_cache_mutation(self):
        hidden, past = torch.randn(2, 1, 16), Cache(2, 3)
        mask = torch.zeros(2, 1, 1, 4)
        mask[:, :, :, 0] = torch.finfo(mask.dtype).min
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash") as call:
            output = self.model.phi(hidden, mask, past_key_value=past)[0]
        call.assert_not_called()
        self.assertEqual(past.updates, 0)
        self.assertTrue(torch.equal(output, hidden+10))

    def test_unexpected_cuda_failures_are_not_silently_swallowed(self):
        hidden = torch.randn(2, 5, 16)
        for error in ("CUDA out of memory", "CUDA illegal memory access"):
            with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                    mock.patch.object(attention, "_call_flash", side_effect=RuntimeError(error)):
                with self.assertRaisesRegex(RuntimeError, error):
                    self.model.phi(hidden, causal_mask(2, 5))

    def test_vision_is_unmasked_and_unsupported_fallback_is_original(self):
        hidden = torch.randn(2, 5, 16)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=cpu_sdpa) as call:
            output, weights = self.model.vision(hidden)
        self.assertFalse(call.call_args.kwargs["causal"])
        self.assertEqual(tuple(output.shape), tuple(hidden.shape))
        self.assertIsNone(weights)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=RuntimeError("No available kernel")):
            self.assertTrue(torch.equal(self.model.vision(hidden)[0], hidden+20))

    def test_fused_call_explicitly_disables_math_and_efficient_fallbacks(self):
        query = torch.randn(2, 2, 5, 8)
        with mock.patch.object(torch.backends.cuda, "sdp_kernel") as context, \
                mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", return_value=query):
            attention._call_flash(query, query, query, causal=False)
        context.assert_called_once_with(enable_flash=True, enable_math=False, enable_mem_efficient=False)

    def test_vision_only_preserves_original_phi(self):
        model = FakeModel()
        original = model.phi.forward
        attention.enable_flash_safe(model, phi=False)
        self.assertEqual(model.phi.forward, original)
        self.assertTrue(hasattr(model.vision, "_flash_safe_original_forward"))

    def test_prefill_only_decode_calls_original_before_any_adapter_work(self):
        model = FakeModel()
        attention.enable_flash_safe(model, prefill_only=True)
        hidden, past = torch.randn(2, 1, 16), Cache(2, 3)
        with mock.patch.object(attention, "_flash_eligible", side_effect=AssertionError("eligibility queried")), \
                mock.patch.object(attention, "_classify_phi_mask", side_effect=AssertionError("mask inspected")), \
                mock.patch.object(attention, "_call_flash", side_effect=AssertionError("flash called")):
            output = model.phi(hidden, torch.zeros(2, 1, 1, 4), past_key_value=past)[0]
        self.assertTrue(torch.equal(output, hidden+10))
        self.assertEqual(past.updates, 0)
        self.assertEqual(model._flash_safe_stats["phi_eager_decode_calls"], 1)

    def test_prefill_only_still_uses_flash_for_prefill_and_vision(self):
        model = FakeModel()
        attention.enable_flash_safe(model, prefill_only=True)
        hidden = torch.randn(2, 5, 16)
        with mock.patch.object(attention, "_flash_eligible", return_value=True), \
                mock.patch.object(attention, "_call_flash", side_effect=cpu_sdpa):
            model.phi(hidden, causal_mask(2, 5))
            model.vision(hidden)
        self.assertEqual(model._flash_safe_stats["phi_flash_calls"], 1)
        self.assertEqual(model._flash_safe_stats["vision_flash_calls"], 1)
        self.assertEqual(model._flash_safe_stats["phi_eager_decode_calls"], 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
