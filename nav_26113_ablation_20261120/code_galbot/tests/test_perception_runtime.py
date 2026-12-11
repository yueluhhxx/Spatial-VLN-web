"""Runtime provenance validation without CUDA, Habitat or provider calls."""
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from spatialvln import perception, perception_service, runner


def runtime_config(backend='eager', memory=False, batch=4):
    return {'attention_backend': backend, 'inference_optimizations': memory,
            'perception_batch_size': batch}


def health(backend='eager', memory=False, batch=4):
    identity = 'SpatialBot-3B-v2:synthetic-checkpoint:tokens90:batch%d:%s' % (batch, backend)
    if memory:
        identity += ':generation_memory_v1'
    return {'backend': {'descriptor': identity}, 'batch_size': batch, 'stream_semantics': True}


class PerceptionRuntimeTests(unittest.TestCase):
    def complete_health(self):
        value = health()
        value.update(source_sha256=runner.implementation_sha256(), max_new_tokens=90,
                     device='cuda:5', pid=123, cache_path='/temporary/one.sqlite', cache_hits=7)
        value['backend'].update(tagger='RAM:weights', grounding='DINO:weights:threshold0.35', input='RGB-D only')
        return value

    def test_server_and_runner_source_hashes_use_identical_algorithm(self):
        self.assertEqual(perception_service.implementation_sha256(), runner.implementation_sha256())

    def test_stable_service_identity_ignores_pid_and_cache_but_freezes_model_code_and_tokens(self):
        metadata = self.complete_health()
        digest = runner.implementation_sha256()
        frozen = runner.stable_perception_identity(metadata, digest)
        metadata.update(pid=456, cache_path='/temporary/two.sqlite', cache_hits=999)
        self.assertEqual(frozen, runner.stable_perception_identity(metadata, digest))
        self.assertNotIn('pid', frozen)
        self.assertNotIn('cache_path', frozen)
        config = dict(runtime_config(), source_sha256=digest, perception_port=18765,
                      perception_identities={'18765': frozen})
        self.assertEqual(runner.validate_perception_runtime(config, metadata)['stable_identity'], frozen)
        for changed in ('descriptor', 'tagger', 'grounding'):
            import copy
            other = copy.deepcopy(metadata)
            if changed == 'descriptor':
                other['backend'][changed] = other['backend'][changed].replace('synthetic-checkpoint', 'changed-checkpoint')
            else:
                other['backend'][changed] += ':changed'
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'frozen port'):
                runner.validate_perception_runtime(config, other)

    def test_source_or_token_mismatch_fails_closed(self):
        digest = runner.implementation_sha256()
        for change in ({'source_sha256': '0'*64}, {'max_new_tokens': 30}, {'max_new_tokens': True}):
            metadata = self.complete_health(); metadata.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.stable_perception_identity(metadata, digest)
        metadata = self.complete_health()
        metadata['backend']['descriptor'] = metadata['backend']['descriptor'].replace('tokens90', 'tokens30')
        with self.assertRaisesRegex(ValueError, 'disagrees with descriptor'):
            runner.stable_perception_identity(metadata, digest)

    def test_freeze_probes_each_port_once_and_closes_clients_on_validation_error(self):
        instances = []
        metadata = self.complete_health()
        def service(port):
            result = SimpleNamespace(backend=metadata, close=Mock())
            instances.append((port, result))
            return result
        with patch.object(perception_service, 'RemotePerception', side_effect=service):
            result = runner.freeze_perception_services(runtime_config(), [1234, 1235, 1234],
                                                       runner.implementation_sha256())
            self.assertEqual(set(result), {'1234', '1235'})
            self.assertEqual([p for p, client in instances], [1234, 1235])
            for port, client in instances:
                client.close.assert_called_once()
            metadata['source_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'source_sha256'):
                runner.freeze_perception_services(runtime_config(), [1234], runner.implementation_sha256())
            instances[-1][1].close.assert_called_once()

    def test_actual_descriptor_constructor_separates_batch_and_memory_cache_identities(self):
        architecture = ModuleType('synthetic_spatialbot_architecture')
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
        modules = {'torch': SimpleNamespace(float16='cpu-test-fp16'),
                   'transformers': transformers, 'transformers.dynamic_module_utils': dynamic,
                   architecture.__name__: architecture}
        identities = []
        with patch.dict('sys.modules', modules), patch.object(perception, '_check_checkpoint'), \
                patch.object(perception, 'checkpoint_identity', return_value='same-checkpoint'):
            for batch, memory in [(4, False), (12, False), (4, True)]:
                descriptor = perception.SpatialBotDescriptor(model_path='/synthetic/SpatialBot', device='cpu',
                    batch_size=batch, attention_backend='eager', inference_optimizations=memory)
                identities.append(descriptor.identity)
                expected = ':batch%d:eager%s' % (batch, ':generation_memory_v1' if memory else '')
                self.assertTrue(descriptor.identity.endswith(expected))
        self.assertEqual(len(set(identities)), 3)
        # The same observed pixels must occupy different cache namespaces.
        from PIL import Image
        image = Image.new('RGB', (2, 2))
        self.assertEqual(len({perception.EvidenceCache.key(identity, [image]) for identity in identities}), 3)

    def test_matching_backend_memory_and_batch_are_accepted(self):
        for backend, memory, batch in [('eager', False, 4), ('flash_prefill', True, 12),
                                       ('flash_vision', True, 4), ('flash_safe', False, 4),
                                       ('sdpa', False, 4)]:
            with self.subTest(backend=backend):
                config, metadata = runtime_config(backend, memory, batch), health(backend, memory, batch)
                result = runner.validate_perception_runtime(config, metadata)
                for key, value in config.items():
                    self.assertEqual(result[key], value)
                self.assertEqual(result['descriptor_identity'], metadata['backend']['descriptor'])

    def test_mismatched_batch_backend_or_memory_is_rejected(self):
        config = runtime_config()
        for metadata in [health(batch=12), health(backend='flash_prefill'), health(memory=True)]:
            with self.subTest(health=metadata):
                with self.assertRaisesRegex(ValueError, 'differs from frozen'):
                    runner.validate_perception_runtime(config, metadata)

    def test_fixed_kv_service_must_match_explicit_frozen_setting(self):
        metadata = health(backend='flash_prefill', memory=True, batch=12)
        metadata['backend']['descriptor'] += ':fixed_kv_v1'
        config = runtime_config('flash_prefill', True, 12)
        with self.assertRaisesRegex(ValueError, 'differs from frozen'):
            runner.validate_perception_runtime(config, metadata)
        config['fixed_kv_cache'] = True
        self.assertIs(runner.validate_perception_runtime(config, metadata)['fixed_kv_cache'], True)
        with self.assertRaisesRegex(ValueError, 'differs from frozen'):
            runner.validate_perception_runtime(config, health('flash_prefill', True, 12))
        config['fixed_kv_cache'] = 1
        with self.assertRaisesRegex(ValueError, 'Invalid expected'):
            runner.validate_perception_runtime(config, metadata)

    def test_health_batch_must_agree_with_descriptor_cache_identity(self):
        metadata = health()
        metadata['batch_size'] = 12
        with self.assertRaisesRegex(ValueError, 'disagrees with descriptor'):
            runner.validate_perception_runtime(runtime_config(batch=12), metadata)

    def test_fp32_k_requires_matching_marker_and_original_decode_backend(self):
        config = dict(runtime_config('flash_prefill', True, 12), fixed_kv_cache=True, fp32_k_cache=True)
        metadata = health('flash_prefill', True, 12)
        metadata['backend']['descriptor'] += ':fixed_kv_v1:fp32_k_v1'
        self.assertTrue(runner.validate_perception_runtime(config, metadata)['fp32_k_cache'])
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(dict(config, fp32_k_cache=False), metadata)
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(dict(config, fixed_kv_cache=False), metadata)
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(dict(config, attention_backend='eager'), metadata)
        metadata['backend']['descriptor'] = metadata['backend']['descriptor'].replace(':fp32_k_v1', '')
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(config, metadata)

    def test_auxiliary_region_device_and_model_must_match_the_port(self):
        metadata = self.complete_health()
        metadata['backend'].update(region_device='cuda:4', region_descriptor=metadata['backend']['descriptor'],
                                   region_parallel_protocol='region_parallel_v1')
        config = dict(runtime_config(), perception_port=1234, region_devices_by_port={'1234': 'cuda:4'})
        self.assertEqual(runner.validate_perception_runtime(config, metadata)['region_device'], 'cuda:4')
        for changed in ({'perception_port': 1235}, {'region_devices_by_port': {}},
                        {'region_devices_by_port': {'1234': 'cuda:5'}}, {'region_devices_by_port': []}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                runner.validate_perception_runtime(dict(config, **changed), metadata)
        metadata['backend']['region_descriptor'] += ':different-weights'
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(config, metadata)
        metadata['backend']['region_descriptor'] = metadata['backend']['descriptor']
        metadata['backend']['region_parallel_protocol'] = 'unknown'
        with self.assertRaises(ValueError):
            runner.validate_perception_runtime(config, metadata)

    def test_freeze_uses_each_ports_explicit_auxiliary_device(self):
        metadata = self.complete_health()
        instances = []
        def service(port):
            import copy
            actual = copy.deepcopy(metadata)
            actual['backend'].update(region_device='cuda:%d' % (port-1230),
                                     region_descriptor=actual['backend']['descriptor'],
                                     region_parallel_protocol='region_parallel_v1')
            client = SimpleNamespace(backend=actual, close=Mock())
            instances.append(client)
            return client
        config = dict(runtime_config(), region_devices_by_port={'1234': 'cuda:4', '1236': 'cuda:6'})
        with patch.object(perception_service, 'RemotePerception', side_effect=service):
            frozen = runner.freeze_perception_services(config, [1234, 1236], runner.implementation_sha256())
        self.assertEqual(frozen['1234']['backend']['region_device'], 'cuda:4')
        self.assertEqual(frozen['1236']['backend']['region_device'], 'cuda:6')
        for client in instances:
            client.close.assert_called_once()

    def test_malformed_or_legacy_service_identities_fail_closed(self):
        identities = [None, '', 'SpatialBot-3B-v2:checkpoint:tokens90:eager',
                      'SpatialBot-3B-v2:checkpoint:tokens90:batch4:eager:unknown_memory',
                      'SpatialBot-3B-v2:checkpoint:tokens90:batch4:unknown',
                      'other-model:checkpoint:tokens90:batch4:eager']
        for identity in identities:
            metadata = health(); metadata['backend']['descriptor'] = identity
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                runner.validate_perception_runtime(runtime_config(), metadata)
        for malformed in [True, '4', 4.0, None]:
            metadata = health(); metadata['batch_size'] = malformed
            with self.subTest(batch=malformed), self.assertRaises(ValueError):
                runner.validate_perception_runtime(runtime_config(), metadata)

    def test_partial_configuration_rejected_but_old_direct_callers_can_skip(self):
        self.assertIsNone(runner.validate_perception_runtime({}, {'fixture': True}))
        for key in runner.PERCEPTION_RUNTIME_KEYS:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Incomplete expected'):
                runner.validate_perception_runtime({key: runtime_config()[key]}, health())
        for config in [runtime_config(batch=True), runtime_config(batch=0),
                       runtime_config(memory=1), runtime_config(backend='unknown')]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                runner.validate_perception_runtime(config, health())

    def test_staged_mode_requires_explicit_stream_capability_even_for_legacy_callers(self):
        for stream in [False, None, 1, 'true']:
            metadata = health(); metadata['stream_semantics'] = stream
            for config in [dict(runtime_config(), staged_perception=True), {'staged_perception': True}]:
                with self.subTest(stream=stream, config=config), self.assertRaisesRegex(ValueError, 'stream_semantics'):
                    runner.validate_perception_runtime(config, metadata)
        self.assertIsNone(runner.validate_perception_runtime({'staged_perception': True}, health()))

    def test_episode_rejects_wrong_service_before_predictor_api_or_simulation_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = dict(runtime_config(), output=tmp, gpu=0, perception_port=12345)
            episode = {'episode_id': 'synthetic'}
            service = SimpleNamespace(backend=health(memory=True), close=Mock())
            predictor, simulator, api = Mock(), Mock(), Mock()
            modules = {'torch': SimpleNamespace(set_num_threads=lambda unused: None),
                       'spatialvln.simulator': SimpleNamespace(Simulation=simulator),
                       'spatialvln.waypoints': SimpleNamespace(WaypointPredictor=predictor),
                       'spatialvln.perception_service': SimpleNamespace(RemotePerception=lambda unused: service),
                       'spatialvln.evaluation': SimpleNamespace(evaluate=Mock())}
            with patch.dict('sys.modules', modules), patch.object(runner, '_PREDICTOR', None), \
                    patch.object(runner, 'ArkClient', api):
                with self.assertRaisesRegex(ValueError, 'differs from frozen'):
                    runner.run_episode((config, episode, None))
            predictor.assert_not_called()
            simulator.assert_not_called()
            api.assert_not_called()
            service.close.assert_called_once()
            failure = json.loads((Path(tmp)/'episodes/synthetic/failed_attempt.json').read_text())
            self.assertEqual(failure['primitive_actions'], 0)
            self.assertEqual(failure['error'], 'ValueError')


if __name__ == '__main__':
    unittest.main()
