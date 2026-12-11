"""CPU checks against the original SpatialBot code with tiny random weights.

These tests load Python architecture code only, never released weights or CUDA.
They prove scheduling/interface contracts, not real-checkpoint caption equality.
"""
from pathlib import Path
import sys
import unittest

import torch

from spatialvln.attention import generation_memory_context, _vision_last_features


class TestGenerationMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path("/raid/data/lu_ckpt/spatialvln/models/SpatialBot-3B")
        if not (source / "modeling_bunny_phi.py").is_file():
            raise unittest.SkipTest("Original SpatialBot architecture source is unavailable")
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls.model_class = get_class_from_dynamic_module(
            "modeling_bunny_phi.BunnyPhiForCausalLM", str(source), local_files_only=True)
        cls.implementation = sys.modules[cls.model_class.__module__]
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "original_threads"):
            torch.set_num_threads(cls.original_threads)

    def setUp(self):
        m = self.implementation
        torch.manual_seed(20261016)
        vision_config = m.SigLipVisionConfig(hidden_size=8, intermediate_size=16,
            num_hidden_layers=2, num_attention_heads=2, image_size=27, patch_size=1)
        self.tower = m.SigLipVisionTower.__new__(m.SigLipVisionTower)
        torch.nn.Module.__init__(self.tower)
        self.tower.config = vision_config
        self.tower.vision_tower = m.SigLipVisionModel(vision_config)
        self.tower.vision_tower.vision_model.head = torch.nn.Identity()
        self.tower.is_loaded = True
        config = m.BunnyPhiConfig(hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=2048, partial_rotary_factor=.5,
            pad_token_id=0, eos_token_id=31, bos_token_id=1)
        self.model = self.model_class(config)
        self.model.model.vision_tower = self.tower
        self.model.model.mm_projector = torch.nn.Linear(8, 16)
        self.model.eval()
        self.images = torch.randn(2, 3, 27, 27)
        self.ids = torch.tensor([[1, -201, -202, 2, 3]])
        self.kwargs = dict(images=self.images, attention_mask=torch.ones_like(self.ids),
            do_sample=False, max_new_tokens=3, use_cache=True, num_beams=1,
            num_return_sequences=1, output_attentions=False, output_hidden_states=False,
            return_dict_in_generate=False, pad_token_id=0)

    def test_vision_matches_original_pre_norm_features_exactly(self):
        with torch.inference_mode():
            original = self.tower(self.images)
            optimized = _vision_last_features(self.tower, self.images)
            post_norm = self.tower.vision_tower(self.images, output_hidden_states=False).last_hidden_state
        self.assertEqual(tuple(optimized.shape), (2, 729, 8))
        self.assertTrue(torch.equal(original, optimized))
        self.assertFalse(torch.allclose(post_norm, original))

    def test_generation_tokens_match_and_original_behavior_is_restored(self):
        with torch.inference_mode():
            original = self.model.generate(self.ids, **self.kwargs)
            with generation_memory_context(self.model, self.kwargs, enabled=True):
                optimized = self.model.generate(self.ids, **self.kwargs)
            restored = self.model.generate(self.ids, **self.kwargs)
        self.assertTrue(torch.equal(original, optimized))
        self.assertTrue(torch.equal(original, restored))

    def test_last_logits_match_without_changing_full_sequence_interface_outside_context(self):
        hidden = torch.randn(1, 5, 16)
        forward = dict(inputs_embeds=hidden, use_cache=True, output_attentions=False,
                       output_hidden_states=False, return_dict=True)
        with torch.inference_mode():
            original = self.model(**forward).logits
            with generation_memory_context(self.model, self.kwargs, enabled=True):
                optimized = self.model(**forward).logits
            restored = self.model(**forward).logits
        self.assertEqual(tuple(original.shape), (1, 5, 32))
        self.assertEqual(tuple(optimized.shape), (1, 1, 32))
        self.assertTrue(torch.allclose(original[:, -1:], optimized, atol=1e-7, rtol=1e-5))
        self.assertTrue(torch.equal(original, restored))

    def test_labels_and_attention_requests_fail_closed_before_head(self):
        with torch.inference_mode():
            with generation_memory_context(self.model, self.kwargs, enabled=True):
                for extras in ({"labels": torch.zeros(1, 5, dtype=torch.long)},
                               {"output_attentions": True}, {"output_hidden_states": True}):
                    forward = dict(inputs_embeds=torch.randn(1, 5, 16), use_cache=True,
                                   output_attentions=False, output_hidden_states=False)
                    forward.update(extras)
                    with self.assertRaisesRegex(RuntimeError, "Full-sequence/training"):
                        self.model(**forward)

    def test_unknown_generation_modes_and_training_fail_before_patching(self):
        original_vision = self.tower.forward
        with torch.inference_mode():
            for update in ({"num_beams": 2}, {"do_sample": True}, {"output_attentions": True},
                           {"temperature": .7}, {"labels": torch.tensor([1])}):
                kwargs = dict(self.kwargs, **update)
                with self.assertRaisesRegex(RuntimeError, "known greedy"):
                    with generation_memory_context(self.model, kwargs, enabled=True):
                        self.fail("Unsupported context was entered")
            self.model.train()
            with self.assertRaisesRegex(RuntimeError, "known greedy"):
                with generation_memory_context(self.model, self.kwargs, enabled=True):
                    self.fail("Training context was entered")
            self.model.eval()
        self.assertEqual(self.tower.forward, original_vision)
        self.assertFalse(self.model.lm_head._forward_pre_hooks)

    def test_gradients_and_unknown_vision_inputs_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "known greedy"):
            with generation_memory_context(self.model, self.kwargs, enabled=True):
                self.fail("Grad-enabled context was entered")
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, "known tensor inference"):
                _vision_last_features(self.tower, [self.images[0]])

    def test_exception_removes_hooks_and_restores_vision_forward(self):
        original_vision = self.tower.forward
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "deliberate"):
                with generation_memory_context(self.model, self.kwargs, enabled=True):
                    raise ValueError("deliberate failure")
        self.assertEqual(self.tower.forward, original_vision)
        self.assertFalse(self.model._forward_pre_hooks)
        self.assertFalse(self.model._forward_hooks)
        self.assertFalse(self.model.lm_head._forward_pre_hooks)
        self.assertFalse(self.model._generation_memory_context_active)

    def test_nested_context_is_rejected(self):
        with torch.inference_mode():
            with generation_memory_context(self.model, self.kwargs, enabled=True):
                with self.assertRaisesRegex(RuntimeError, "cannot overlap"):
                    with generation_memory_context(self.model, self.kwargs, enabled=True):
                        self.fail("Nested context was entered")


if __name__ == "__main__":
    unittest.main()
