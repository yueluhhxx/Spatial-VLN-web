"""Independent-model region overlap contracts, entirely CPU/fake inference."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from spatialvln import perception
from spatialvln.perception import (SpatialPerception, VIEW_PROMPT, REGION_PROMPT,
                                   regional_panoramas)


class Descriptor:
    identity = "synthetic:tokens90:batch12:flash_prefill:generation_memory_v1:fixed_kv_v1:fp32_k_v1"
    path = Path('/synthetic/SpatialBot-3B')
    batch_size = 12
    max_new_tokens = 90
    attention_backend = 'flash_prefill'
    inference_optimizations = True
    fixed_kv_cache = True
    fp32_k_cache = True

    def __init__(self, device='cpu:0', hook=None):
        self.device = device
        self.model = object()
        self.hook = hook
        self.calls = []

    def describe(self, sets, prompt):
        self.calls.append((threading.get_ident(), prompt, sets))
        if self.hook is not None:
            self.hook(sets, prompt)
        return ['Visible %s %s.' % ('region' if prompt == REGION_PROMPT else 'view',
                                   np.asarray(images[0])[0, 0, 0]) for images in sets]


class Tagger:
    identity = 'synthetic-ram'

    def __init__(self, hook=None):
        self.hook = hook
        self.calls = []

    def tag(self, images):
        self.calls.append(images)
        if self.hook is not None:
            self.hook(images)
        return [['chair'] for _ in images]


class Detector:
    identity = 'synthetic-dino'

    def detect(self, images):
        raise AssertionError('Chair-only tags must not trigger door detection')


class RegionParallelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.models = []
        self.addCleanup(self.close_models)

    def close_models(self):
        for model in self.models:
            model.close()

    def make(self, parallel=True, primary=None, region=None, tagger=None):
        primary = primary or Descriptor()
        options = dict(device='cpu:0', descriptor=primary, tagger=tagger or Tagger(),
                       detector=Detector(), cache_path=Path(self.temp.name)/('%d.sqlite' % len(self.models)))
        if parallel:
            options.update(region_device='cpu:1', region_descriptor=region or Descriptor('cpu:1'))
        model = SpatialPerception(**options)
        self.models.append(model)
        return model

    @staticmethod
    def inputs(offset=0):
        rgb = np.stack([np.full((24, 24, 3), offset+i, np.uint8) for i in range(12)])
        return rgb, np.full((12, 24, 24), 2.0, np.float32)

    def test_default_has_no_worker_or_second_model_and_preserves_call_order(self):
        events = []
        primary = Descriptor(hook=lambda sets, prompt: events.append(prompt))
        model = self.make(False, primary=primary, tagger=Tagger(lambda images: events.append('ram')))
        result = model.observe(*self.inputs())
        self.assertEqual(events, ['ram', VIEW_PROMPT, REGION_PROMPT])
        self.assertIsNone(model._region_pool)
        self.assertIsNone(model.region_descriptor)
        self.assertNotIn('region_descriptor', model.backend)
        self.assertNotIn('region_parallel', result['perception'])

    def test_region_work_overlaps_original_ram_and_views_before_semantics_and_doors(self):
        started, views_running = threading.Event(), threading.Event()
        finished = threading.Event()

        def region_work(sets, prompt):
            self.assertEqual(prompt, REGION_PROMPT)
            self.assertEqual(len(sets), 4)
            self.assertTrue(all(len(images) == 1 for images in sets))
            started.set()
            self.assertTrue(views_running.wait(3), 'Main view generation never overlapped')
            finished.set()

        def tags_work(images):
            self.assertEqual(len(images), 16)  # no RAM batching change
            self.assertTrue(started.wait(3))
            self.assertFalse(finished.is_set())

        def views_work(sets, prompt):
            self.assertEqual(prompt, VIEW_PROMPT)
            self.assertEqual(len(sets), 12)
            self.assertTrue(all(len(images) == 2 for images in sets))
            self.assertFalse(finished.is_set())
            views_running.set()

        model = self.make(primary=Descriptor(hook=views_work),
                          region=Descriptor('cpu:1', region_work), tagger=Tagger(tags_work))
        callbacks = []
        original_doors = model._doors

        def doors(*args):
            self.assertTrue(callbacks)
            self.assertTrue(finished.is_set())
            return original_doors(*args)

        def semantics(evidence):
            self.assertTrue(finished.is_set())
            self.assertEqual(len(evidence['views']), 12)
            self.assertEqual(len(evidence['regions']), 4)
            callbacks.append(evidence)

        with patch.object(model, '_doors', side_effect=doors):
            result = model.observe(*self.inputs(), semantics_callback=semantics)
        expected_regions = regional_panoramas(self.inputs()[0])
        for expected, actual in zip(expected_regions, model.region_descriptor.calls[0][2]):
            np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual[0]))
        self.assertNotEqual(model.descriptor.calls[0][0], model.region_descriptor.calls[0][0])
        self.assertGreaterEqual(result['perception']['region_parallel']['worker_seconds'], 0)
        self.assertIn('join wait only', result['perception']['region_parallel']['timing_note'])

    def test_parallel_and_serial_full_evidence_are_identical_with_same_fake_models(self):
        serial = self.make(False).observe(*self.inputs())
        parallel = self.make().observe(*self.inputs())
        serial.pop('perception'); parallel.pop('perception')
        self.assertEqual(serial, parallel)

    def test_persistent_thread_cache_namespace_and_observation_recovery(self):
        model = self.make()
        rgb, depth = self.inputs()
        # Serial namespace must not be mistaken for region-worker provenance.
        model._cached_descriptions([[im] for im in regional_panoramas(rgb)], REGION_PROMPT)
        first = model.observe(rgb, depth)
        self.assertEqual(len(model.region_descriptor.calls), 1)
        model.observe(rgb, depth)
        self.assertEqual(len(model.region_descriptor.calls), 1)
        second = model.observe(*self.inputs(20))
        self.assertEqual(len(model.region_descriptor.calls), 2)
        self.assertEqual(model.region_descriptor.calls[0][0], model.region_descriptor.calls[1][0])
        self.assertNotEqual(first['regions'][0]['description'], second['regions'][0]['description'])
        self.assertEqual(model.backend['region_descriptor'], model.descriptor.identity)
        self.assertEqual(model.backend['region_device'], 'cpu:1')

    def test_main_failure_joins_worker_preserves_exception_and_can_recover(self):
        started, release, failed = threading.Event(), threading.Event(), threading.Event()
        original = LookupError('synthetic main failure')

        def region_work(sets, prompt):
            started.set()
            self.assertTrue(release.wait(3))

        def fail_once(images):
            if not failed.is_set():
                self.assertTrue(started.wait(3))
                failed.set()
                raise original

        model = self.make(region=Descriptor('cpu:1', region_work), tagger=Tagger(fail_once))
        callbacks = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(model.observe, *self.inputs(), semantics_callback=callbacks.append)
            try:
                self.assertTrue(failed.wait(3))
                self.assertFalse(pending.done())
            finally:
                release.set()
            with self.assertRaises(LookupError) as raised:
                pending.result(timeout=3)
            self.assertIs(raised.exception, original)
        self.assertFalse(callbacks)
        self.assertEqual(len(model.observe(*self.inputs())['regions']), 4)

    def test_region_failure_prevents_semantics_and_doors_then_recovers(self):
        calls = []

        def fail_once(sets, prompt):
            calls.append(True)
            if len(calls) == 1:
                raise ValueError('synthetic region failure')

        model = self.make(region=Descriptor('cpu:1', fail_once))
        callbacks = []
        with patch.object(model, '_doors') as doors:
            with self.assertRaisesRegex(ValueError, 'synthetic region'):
                model.observe(*self.inputs(), semantics_callback=callbacks.append)
            doors.assert_not_called()
        self.assertFalse(callbacks)
        self.assertEqual(len(model.observe(*self.inputs())['regions']), 4)
        self.assertEqual(len(model.descriptor.calls), 1)  # valid view cache retained

    def test_simultaneous_errors_do_not_replace_original_main_error(self):
        started = threading.Event()
        main_error = LookupError('primary')

        def region_work(sets, prompt):
            started.set()
            raise ValueError('region')

        def main_work(images):
            self.assertTrue(started.wait(3))
            raise main_error

        model = self.make(region=Descriptor('cpu:1', region_work), tagger=Tagger(main_work))
        with self.assertRaises(LookupError) as raised:
            model.observe(*self.inputs())
        self.assertIs(raised.exception, main_error)
        self.assertEqual(main_error.region_worker_error_type, 'ValueError')

    def test_close_waits_for_active_work_is_idempotent_and_rejects_new_observation(self):
        started, release = threading.Event(), threading.Event()

        def region_work(sets, prompt):
            started.set()
            self.assertTrue(release.wait(3))

        model = self.make(region=Descriptor('cpu:1', region_work))
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(model.observe, *self.inputs())
            try:
                self.assertTrue(started.wait(3))
                closing = pool.submit(model.close)
                self.assertFalse(closing.done())
            finally:
                release.set()
            self.assertEqual(len(pending.result(timeout=3)['regions']), 4)
            closing.result(timeout=3)
        model.close()
        self.assertTrue(all(not worker.is_alive() for worker in model._region_pool._threads))
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            model.observe(*self.inputs())

    def test_two_concurrent_observations_do_not_mix_models_or_captions(self):
        started, release, second_submitted = threading.Event(), threading.Event(), threading.Event()

        def region_work(sets, prompt):
            started.set()
            self.assertTrue(release.wait(3))

        model = self.make(region=Descriptor('cpu:1', region_work))

        def second_observation():
            second_submitted.set()
            return model.observe(*self.inputs(20))

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(model.observe, *self.inputs())
            try:
                self.assertTrue(started.wait(3))
                second = pool.submit(second_observation)
                self.assertTrue(second_submitted.wait(3))
                self.assertEqual(len(model.region_descriptor.calls), 1)
            finally:
                release.set()
            result1, result2 = first.result(timeout=3), second.result(timeout=3)
        self.assertEqual(len(model.region_descriptor.calls), 2)
        for expected, actual in zip((0, 20), (result1, result2)):
            self.assertEqual(actual['views'][0]['description'], 'Visible view %d.' % expected)
            self.assertEqual(actual['regions'][0]['description'], 'Visible region %d.' % (expected+1))

    def test_auxiliary_constructor_inherits_all_frozen_inference_options(self):
        primary, auxiliary = Descriptor(), Descriptor('cpu:1')
        with patch.object(perception, 'SpatialBotDescriptor', return_value=auxiliary) as factory:
            model = SpatialPerception(descriptor=primary, tagger=Tagger(), detector=Detector(),
                cache_path=Path(self.temp.name)/'factory.sqlite', region_device='cpu:1')
            self.models.append(model)
        factory.assert_called_once_with(model_path=primary.path, device='cpu:1', batch_size=12,
            max_new_tokens=90, attention_backend='flash_prefill', inference_optimizations=True,
            fixed_kv_cache=True, fp32_k_cache=True)

    def test_shared_model_different_settings_and_same_device_are_rejected(self):
        primary = Descriptor()
        shared_model = Descriptor('cpu:1'); shared_model.model = primary.model
        different = Descriptor('cpu:1'); different.identity += ':changed'
        wrong_device = Descriptor('cpu:0')
        for region in (primary, shared_model, different, wrong_device):
            with self.subTest(region=region), self.assertRaises(ValueError):
                self.make(primary=primary, region=region)
        for device in ('cpu:0', '', 4):
            with self.subTest(device=device), self.assertRaises(ValueError):
                SpatialPerception(descriptor=primary, tagger=Tagger(), detector=Detector(),
                                  region_device=device, region_descriptor=Descriptor('cpu:1'))

    def test_invalid_region_count_is_not_partially_cached(self):
        region = Descriptor('cpu:1')
        model = self.make(region=region)
        with patch.object(region, 'describe', return_value=['short']*3):
            with self.assertRaisesRegex(RuntimeError, 'caption count'):
                model.observe(*self.inputs())
        model.observe(*self.inputs())
        self.assertEqual(len(region.calls[0][2]), 4)


class DescriptorFP32KeyTests(unittest.TestCase):
    def fake_modules(self):
        architecture = ModuleType('synthetic_region_spatialbot')
        architecture.build_vision_tower = object()
        self.original_factory = architecture.build_vision_tower
        self.loaded = []

        def load(*args, **kwargs):
            self.assertIsNot(architecture.build_vision_tower, self.original_factory)
            tower = SimpleNamespace(load_model=lambda: None, to=lambda **unused: None)
            model = SimpleNamespace(get_vision_tower=lambda: tower)
            model.eval = lambda: model
            model.to = lambda *unused: model
            self.loaded.append(model)
            return model, {}

        architecture.Model = type('Model', (), {'__module__': architecture.__name__,
                                               'from_pretrained': staticmethod(load)})
        transformers = ModuleType('transformers')
        transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace())
        transformers.AutoTokenizer = SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(eos_token='<eos>'))
        dynamic = ModuleType('transformers.dynamic_module_utils')
        dynamic.get_class_from_dynamic_module = lambda *args, **kwargs: architecture.Model
        return architecture, {'torch': SimpleNamespace(float16='cpu-test-fp16'),
                             'transformers': transformers,
                             'transformers.dynamic_module_utils': dynamic,
                             architecture.__name__: architecture}

    def test_fp32_flag_environment_identity_and_independent_restored_factories(self):
        architecture, modules = self.fake_modules()
        with patch.dict('sys.modules', modules), patch.object(perception, '_check_checkpoint'), \
                patch.object(perception, 'checkpoint_identity', return_value='same-checkpoint'), \
                patch('spatialvln.attention.enable_flash_safe') as attention, \
                patch.dict('os.environ', {'SPATIALVLN_FP32_K_CACHE': '1'}):
            options = dict(model_path='/synthetic/model', device='cpu', batch_size=12,
                           attention_backend='flash_prefill', fixed_kv_cache=True,
                           inference_optimizations=True)
            enabled = perception.SpatialBotDescriptor(**options)
            disabled = perception.SpatialBotDescriptor(fp32_k_cache=False, **options)
            self.assertIsNot(enabled.model, disabled.model)
            self.assertEqual(enabled.identity, disabled.identity+':fp32_k_v1')
            self.assertTrue(enabled.fp32_k_cache)
            self.assertFalse(disabled.fp32_k_cache)
            self.assertIs(architecture.build_vision_tower, self.original_factory)
            self.assertEqual([call.args[0] for call in attention.call_args_list], self.loaded)

    def test_bad_fp32_configuration_rejected_before_checkpoint_load(self):
        _, modules = self.fake_modules()
        with patch.dict('sys.modules', modules), patch.object(perception, '_check_checkpoint') as weights:
            for options in (dict(fp32_k_cache=True, fixed_kv_cache=False, attention_backend='flash_prefill'),
                            dict(fp32_k_cache=True, fixed_kv_cache=True, attention_backend='eager'),
                            dict(fp32_k_cache=1, fixed_kv_cache=True)):
                with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                    perception.SpatialBotDescriptor(**options)
            with patch.dict('os.environ', {'SPATIALVLN_FP32_K_CACHE': 'invalid'}), self.assertRaises(ValueError):
                perception.SpatialBotDescriptor()
            weights.assert_not_called()

    def test_model_loading_exception_restores_shared_module_factory(self):
        architecture, modules = self.fake_modules()
        with patch.dict('sys.modules', modules), patch.object(perception, '_check_checkpoint'), \
                patch.object(perception, 'checkpoint_identity', return_value='same-checkpoint'), \
                patch.object(architecture.Model, 'from_pretrained', side_effect=LookupError('load')):
            with self.assertRaises(LookupError):
                perception.SpatialBotDescriptor(fp32_k_cache=False, fixed_kv_cache=False,
                                               attention_backend='eager')
        self.assertIs(architecture.build_vision_tower, self.original_factory)

    def test_describe_passes_fp32_flag_to_own_instance_context(self):
        import torch
        from PIL import Image

        class Tokenizer:
            pad_token_id = 0
            def __call__(self, text):
                return SimpleNamespace(input_ids=[1])
            def batch_decode(self, generated, **kwargs):
                return ['Visible room.' for _ in generated]

        model = SimpleNamespace(config=object(), dtype=torch.float32)
        model.process_images = lambda images, config: torch.zeros(len(images), 1)
        model.generate = lambda ids, **kwargs: torch.cat([ids, torch.ones(len(ids), 1, dtype=ids.dtype)], dim=1)
        descriptor = SimpleNamespace(torch=torch, device='cpu', batch_size=12, max_new_tokens=90,
            tokenizer=Tokenizer(), model=model, inference_optimizations=True, fixed_kv_cache=True,
            fp32_k_cache=True)
        calls = []

        @contextmanager
        def context(received_model, kwargs, **flags):
            self.assertIs(received_model, model)
            calls.append(flags)
            yield

        with patch('spatialvln.attention.generation_memory_context', side_effect=context), \
                patch('spatialvln.attention.fixed_kv_cache_context', side_effect=context):
            result = perception.SpatialBotDescriptor.describe(descriptor, [[Image.new('RGB', (2, 2))]], REGION_PROMPT)
        self.assertEqual(result, ['Visible room.'])
        self.assertEqual(calls, [{'enabled': True}, {'enabled': True, 'fp32_keys': True}])


if __name__ == '__main__':
    unittest.main()
