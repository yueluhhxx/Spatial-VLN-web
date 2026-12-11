#!/usr/bin/env python3
"""Time one fresh frozen-snapshot launcher invocation; never create its output.

This script starts real models when executed. Tests use a fake run_eval.sh.
Credentials remain inherited; only explicitly listed performance settings are
overridden, and no inherited environment is logged or serialized.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid


CONTROL_ROOT = Path(os.environ.get('SPATIALVLN_DATA_ROOT', '/raid/data/lu_ckpt/spatialvln')) / 'control'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def source_hash(root):
    sources = sorted((root / 'spatialvln').glob('*.py'))
    if not sources:
        raise ValueError('Snapshot must contain spatialvln/*.py')
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_indices(value, distinct=True):
    if not isinstance(value, str) or re.fullmatch(r'[0-9]+(?:,[0-9]+)*', value) is None:
        raise argparse.ArgumentTypeError('Use comma-separated nonnegative CUDA indices')
    result = [int(item) for item in value.split(',')]
    if distinct and len(set(result)) != len(result):
        raise argparse.ArgumentTypeError('CUDA indices within one list must be distinct')
    return result


def region_gpu_indices(value):
    # Distinct model instances may share an auxiliary GPU. Port order, rather
    # than the device set, determines each service's explicit region placement.
    return gpu_indices(value, distinct=False)


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('Value must be positive')
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument('--root', type=Path, required=True, help='Frozen snapshot with scripts/run_eval.sh')
    result.add_argument('--output', type=Path, required=True, help='Fresh path created by run_eval.sh, not this wrapper')
    result.add_argument('--log', type=Path, required=True, help='Fresh file below this script\'s control directory')
    result.add_argument('--perception-gpus', type=gpu_indices, required=True)
    result.add_argument('--region-gpus', type=region_gpu_indices)
    result.add_argument('--sim-gpu', type=int, required=True)
    result.add_argument('--workers', type=positive, required=True)
    result.add_argument('--port', type=positive, required=True)
    result.add_argument('--fp32-k-cache', action='store_true', default=False)
    result.add_argument('--manifest', type=Path, required=True)
    result.add_argument('--dataset', type=Path, required=True)
    result.add_argument('--max-steps', type=positive,
                        help='Optional development smoke budget; omitted for full evaluation')
    return result


def validate(args):
    # lexists also refuses broken symlinks; resolve alone would hide them.
    if os.path.lexists(str(args.output.expanduser())):
        raise ValueError('Output already exists; choose a fresh --output')
    if os.path.lexists(str(args.log.expanduser())):
        raise ValueError('Log already exists; choose a fresh --log')
    root, output, log = (path.expanduser().resolve() for path in (args.root, args.output, args.log))
    launcher = root / 'scripts/run_eval.sh'
    if not root.is_dir() or not launcher.is_file():
        raise ValueError('Snapshot root must contain scripts/run_eval.sh')
    if CONTROL_ROOT not in log.parents or not log.parent.is_dir():
        raise ValueError('--log must have an existing parent below the control directory')
    if (output == root or root in output.parents or output in root.parents
            or log == output or output in log.parents or root in log.parents):
        raise ValueError('Keep output, control log and frozen snapshot separate')
    if args.sim_gpu < 0 or args.port + len(args.perception_gpus) - 1 > 65535:
        raise ValueError('Invalid simulation GPU or perception port range')
    if args.region_gpus is not None:
        if len(args.region_gpus) != len(args.perception_gpus):
            raise ValueError('Provide one auxiliary region GPU per perception service')
        if set(args.region_gpus) & set(args.perception_gpus):
            raise ValueError('Auxiliary region GPUs must be distinct from primary perception GPUs')
    for path in (args.manifest, args.dataset):
        if not path.is_file():
            raise ValueError('Manifest and dataset must be existing files')
    timer = log.with_name(log.name + '.launcher_timing.json')
    if os.path.lexists(str(timer)):
        raise ValueError('Control timer already exists; choose a fresh --log')
    return root, output, log, launcher, timer


def owns_output(output, shell_pid):
    """Require the guarded launcher's own PID marker before writing its run.

    Two wrappers with different logs can race for one new output. The losing
    shell must record its costs only in control, never in the winner's run.
    """
    if shell_pid is None or not output.is_dir() or output.is_symlink():
        return False
    expression = re.compile(r'^launcher invocation [0-9]{8}T[0-9]{6}Z-' + str(shell_pid) + r' resume=0$')
    try:
        with (output / 'evaluation.log').open() as stream:
            return any(expression.fullmatch(line.rstrip('\n')) for line in stream)
    except OSError:
        return False


def save_control(stream, record):
    stream.seek(0)
    json.dump(record, stream, indent=2, allow_nan=False)
    stream.write('\n')
    stream.truncate()
    stream.flush()
    os.fsync(stream.fileno())


def publish_output_timer(path, record):
    """Publish completely written JSON, without replacing any existing file."""
    temporary = path.with_name('.launcher_timing.' + record['invocation_id'] + '.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(str(temporary), str(path))  # Atomic, fails if target exists.
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def run(args):
    root, output, log, launcher, timer = validate(args)
    source_before, launcher_before = source_hash(root), file_hash(launcher)
    settings = {
        'SPATIALVLN_OUTPUT': str(output),
        'SPATIALVLN_PERCEPTION_GPUS': ','.join(map(str, args.perception_gpus)),
        'SPATIALVLN_REGION_GPUS': ','.join(map(str, args.region_gpus or [])),
        'SPATIALVLN_SIM_GPU': str(args.sim_gpu),
        'SPATIALVLN_WORKERS': str(args.workers),
        'SPATIALVLN_PORT': str(args.port),
        'SPATIALVLN_ATTENTION': 'flash_prefill',
        'SPATIALVLN_INFERENCE_OPTIMIZATIONS': '1',
        'SPATIALVLN_FIXED_KV_CACHE': '1',
        'SPATIALVLN_FP32_K_CACHE': '1' if args.fp32_k_cache else '0',
        'SPATIALVLN_BATCH_SIZE': '12',
        'SPATIALVLN_CACHE_PATH': str(output / 'perception.sqlite'),
    }
    env = os.environ.copy()
    env.update(settings)
    command = ['bash', str(launcher), '--staged-perception', '--api-direct',
               '--manifest', str(args.manifest.resolve()), '--dataset', str(args.dataset.resolve())]
    if args.max_steps is not None:
        command.extend(['--max-steps', str(args.max_steps)])
    inputs = {name: {'path': str(path.resolve()), 'sha256': file_hash(path)}
              for name, path in (('manifest', args.manifest), ('dataset', args.dataset))}
    reference = Path(str(args.dataset.resolve()).replace('.json.gz', '_gt.json.gz'))
    if not reference.is_file():
        raise ValueError('Dataset must have its corresponding _gt.json.gz reference file')
    inputs['reference'] = {'path': str(reference.resolve()), 'sha256': file_hash(reference)}
    record = {
        'format_version': 1, 'invocation_id': uuid.uuid4().hex, 'status': 'starting',
        'kind': 'subprocess_monotonic', 'elapsed_clock': 'time.monotonic',
        'root': str(root), 'output': str(output), 'log': str(log), 'control_timer': str(timer),
        'command': command, 'explicit_runtime_environment': settings,
        'evaluation_inputs': inputs,
        'workers': args.workers, 'perception_gpus': args.perception_gpus,
        'region_gpus': args.region_gpus or [], 'simulator_gpu': args.sim_gpu,
        'source_sha256': source_before,
        'source_sha256_before': source_before, 'launcher_sha256_before': launcher_before,
        'timing_wrapper_sha256': file_hash(Path(__file__)),
        'service_cleanup_waited': False,
        'scope': 'Monotonic wall from subprocess creation attempt through bash launcher exit, including its EXIT trap dispatch. Does not wait for service termination or GPU memory release; excludes wrapper hashing and timer persistence.',
        'cost_aggregation': 'Control and output timer are duplicate records of this invocation_id; never sum them.',
    }
    # Reserve only control files. Never mkdir/touch output before the child.
    with log.open('x') as log_stream, timer.open('x+') as timer_stream:
        save_control(timer_stream, record)
        child, received_signals = None, []
        previous_handlers = {}

        def forward_signal(signum, frame):
            received_signals.append(signum)
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    pass

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, forward_signal)
        record['started_utc'] = utc_now()
        started = time.monotonic()
        try:
            child = subprocess.Popen(command, cwd=str(root), env=env, stdout=log_stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            record['shell_pid'] = child.pid
            for signum in received_signals:
                if child.poll() is None:
                    os.killpg(child.pid, signum)
            returncode = child.wait()
            record['child_returncode'] = returncode
            record['exit_status'] = returncode if returncode >= 0 else 128-returncode
            record['status'] = 'shell_exited'
        except OSError as error:
            record.update(status='launch_error', error_type=type(error).__name__,
                          child_returncode=None, exit_status=127)
        finally:
            ended = time.monotonic()
            record['finished_utc'] = utc_now()
            record['end_to_end_seconds'] = ended-started
            record['signals_forwarded'] = received_signals
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
        # Preserve subprocess's negative signal return code in the common
        # reporting field; exit_status separately records shell-style 128+sig.
        record['exit_code'] = record['child_returncode']
        try:
            record['source_sha256_after'] = source_hash(root)
            record['launcher_sha256_after'] = file_hash(launcher)
            record['source_unchanged'] = (record['source_sha256_after'] == source_before
                                          and record['launcher_sha256_after'] == launcher_before)
        except (ValueError, OSError) as error:
            record.update(source_sha256_after=None, launcher_sha256_after=None,
                          source_unchanged=False, source_check_error_type=type(error).__name__)
        record['output_ownership_verified'] = owns_output(output, child.pid if child is not None else None)
        try:
            record['inputs_unchanged'] = all(
                Path(item['path']).is_file() and file_hash(Path(item['path'])) == item['sha256']
                for item in inputs.values())
        except OSError as error:
            record.update(inputs_unchanged=False, input_check_error_type=type(error).__name__)
        record['wrapper_exit_status'] = record['exit_status']
        if (not record['source_unchanged'] or not record['inputs_unchanged']) and record['wrapper_exit_status'] == 0:
            record['wrapper_exit_status'] = 2
        record['output_timer_published'] = False
        if record['output_ownership_verified']:
            try:
                record['output_timer_published'] = True
                publish_output_timer(output / 'launcher_timing.json', record)
            except OSError as error:
                record['output_timer_published'] = False
                record['timer_publish_error_type'] = type(error).__name__
                if record['wrapper_exit_status'] == 0:
                    record['wrapper_exit_status'] = 2
        else:
            record['output_timer_note'] = 'Output absent or guarded-launcher ownership unverified; timing is preserved only in control.'
            if record['wrapper_exit_status'] == 0:
                record['wrapper_exit_status'] = 2
        save_control(timer_stream, record)
    return record['wrapper_exit_status'], timer


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        status, timer = run(args)
    except (ValueError, OSError) as error:
        arguments.error(type(error).__name__ + ': ' + str(error))
    print(str(timer))
    return status


if __name__ == '__main__':
    sys.exit(main())
