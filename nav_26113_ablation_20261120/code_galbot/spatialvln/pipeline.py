"""Overlap independent observation work while retaining planner dependencies."""
import time


def prepare_observation(planner, perception, predictor, rgb, depth, motion, staged=False):
    """Return full evidence only after geometry and filtering both finish.

    The reported phase ownership is disjoint wall time in the caller. In staged
    mode perception means uncovered waiting, not total GPU/RPC duration. Actual
    overlapping spans are separately named diagnostics and must not be summed.
    Simulator/CWP operations stay on the owning thread; background work is HTTP.
    """
    stages = {"perception": 0., "waypoints": 0., "reasoning": 0.}
    started = time.monotonic()
    job = None
    try:
        if staged:
            job = perception.start_observation(rgb, depth)
            launch_done = time.monotonic()
            stages["perception"] += launch_done-started
            candidates = predictor.predict(rgb, depth)
            waypoints_done = time.monotonic()
            stages["waypoints"] += waypoints_done-launch_done
            semantics = job.semantics.result()
            semantics_received = time.monotonic()
            stages["perception"] += semantics_received-waypoints_done
            filtered = planner._filter_observation(semantics)
            filter_done = time.monotonic()
            stages["reasoning"] += filter_done-semantics_received
            raw = job.complete.result()
            full_received = time.monotonic()
            stages["perception"] += full_received-filter_done
            evidence = planner.prepare(raw, motion, prefiltered=filtered)
            prepare_done = time.monotonic()
            stages["reasoning"] += prepare_done-full_received
            overlap = {"mode": "staged", "rpc_joined_seconds": full_received-started,
                       "semantics_received_seconds": semantics_received-started,
                       "filter_seconds": filter_done-semantics_received,
                       "full_result_wait_after_filter_seconds": full_received-filter_done,
                       "timing_scope": "Overlapping diagnostics; do not add to disjoint stage times."}
        else:
            raw = perception.observe(rgb, depth)
            received = time.monotonic()
            stages["perception"] += received-started
            candidates = predictor.predict(rgb, depth)
            predicted = time.monotonic()
            stages["waypoints"] += predicted-received
            evidence = planner.prepare(raw, motion)
            prepared = time.monotonic()
            stages["reasoning"] += prepared-predicted
            overlap = {"mode": "serial"}
    except BaseException as error:
        # Preserve the exception's original type/traceback. Only completed,
        # non-overlapping caller intervals are attributed; interrupted work is
        # still included in elapsed time. Runner owns final cleanup accounting.
        error.pipeline_completed_stage_seconds = dict(stages)
        error.pipeline_elapsed_seconds = time.monotonic()-started
        if job is not None:
            try:
                job.cancel()
            except Exception as cancel_error:
                # Cleanup must never hide the predictor/filter/model failure.
                error.pipeline_cancel_error_type = type(cancel_error).__name__
        raise
    overlap["prepare_wall_seconds"] = time.monotonic()-started
    return raw, evidence, candidates, stages, overlap


def observe_probe_during_return(planner, perception, rgb, depth, return_to_origin, staged=False):
    """Capture probe evidence while physically returning on the calling thread.

    Returns ``(raw_or_none, returned, prefiltered_or_none, overlap)``. The caller
    owns real action accounting, odometry, fusion, and the entire probe timing
    bucket. No memory/progress changes occur here. In staged mode a failed
    physical return cancels only this observation and returns no evidence; the
    caller must reobserve its actual pose instead of fusing original-frame data.
    Default serial mode retains observe -> return and leaves filtering to fusion.
    """
    started = time.monotonic()
    job, returned = None, None
    try:
        if not staged:
            raw = perception.observe(rgb, depth)
            observed = time.monotonic()
            returned = return_to_origin()
            overlap = {"mode": "serial", "return_seconds": time.monotonic()-observed}
            prefiltered = None
        else:
            # A launch error must not bypass the required physical return. Model
            # failures normally arrive through futures after return has finished.
            launch_error = None
            try:
                job = perception.start_observation(rgb, depth)
            except Exception as error:
                launch_error = error
            launched = time.monotonic()
            returned = return_to_origin()
            return_done = time.monotonic()
            if launch_error is not None:
                raise launch_error
            if not isinstance(returned, dict) or not isinstance(returned.get("returned"), bool):
                raise ValueError("Probe return callback must report a boolean returned field")
            overlap = {"mode": "staged", "return_seconds": return_done-launched,
                       "timing_scope": "Overlapping diagnostics; entire operation belongs to probe time."}
            if not returned["returned"]:
                job.cancel()
                overlap.update({"observation_cancelled": True,
                                "probe_observation_wall_seconds": time.monotonic()-started})
                return None, returned, None, overlap
            semantics = job.semantics.result()
            semantics_received = time.monotonic()
            # Stay on the owner thread: no simultaneous access to planner audit,
            # client state, or future memory/progress updates is introduced.
            prefiltered = planner._filter_observation(semantics)
            filter_done = time.monotonic()
            raw = job.complete.result()
            full_received = time.monotonic()
            overlap.update({"semantics_received_seconds": semantics_received-started,
                            "filter_seconds": filter_done-semantics_received,
                            "rpc_joined_seconds": full_received-started,
                            "full_result_wait_after_filter_seconds": full_received-filter_done,
                            "observation_cancelled": False})
    except BaseException as error:
        # These are diagnostics only: runner counts the complete CSE interval in
        # its probe bucket, including failed work and actual return actions.
        error.probe_pipeline_elapsed_seconds = time.monotonic()-started
        error.probe_return_result = returned
        if job is not None:
            try:
                job.cancel()
            except Exception as cancel_error:
                error.pipeline_cancel_error_type = type(cancel_error).__name__
        raise
    overlap["probe_observation_wall_seconds"] = time.monotonic()-started
    return raw, returned, prefiltered, overlap
