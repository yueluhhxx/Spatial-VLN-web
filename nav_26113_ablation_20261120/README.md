# nav-26113 review ablations

This package copies the evaluated `code_galbot` implementation into an isolated
experiment source tree. The original archived package and its results are not
modified. Both jobs use `qwen3.7-max`, the official Open-Nav 100 input, the
same model assets, the same controller and the same navigation budgets.

## Cohorts and arms

`nav-26113-core400` runs M0, M1, M2 and M3 on all 100 official episodes: 400
episode rollouts. M0 has neither PSP nor CSE; M1 has PSP only; M2 has CSE only;
M3 has both. The waypoint and directional decision branches remain in every
arm so that conflict can be measured even when physical exploration is off.

`nav-26113-mechanism210` runs S1, S2, S3, E1, E2, E3 and E4 on the same frozen,
scene-stratified 30 episodes: 210 episode rollouts. S1 bypasses semantic
filtering, S2 masks structured door evidence, and S3 freezes persistent region
memory. E1 uses a random trigger and random feasible target; E2 explores at
every eligible decision with a random feasible target; E3 uses conflict
triggering and a random feasible target; E4 uses the original conflict trigger
and target selection, but continues from the probed pose after reobservation.
The random trigger probability is fixed at 0.34 from a prior diagnostic run;
random choices use a deterministic per-episode seed. All probes are charged to
the same 150-action exploration and 500-action episode budgets.

The 30-episode cohort is a diagnostic study. It does not establish a small
success-rate gain or replace a full val-unseen evaluation. No archived result is
imported into these new runs.

## Runtime and validation

Each DLC job requests one pod with eight PPU cards, 80 CPUs and 800 GiB RAM,
matching the resource envelope of `nav-26113`. Arms run sequentially within
their job. Each arm has its own result directory, source snapshot, config,
episode logs and completion check; completed arms are published independently.
The job fails if any arm has missing episodes or evaluation errors.

Local CPU tests cover all 11 arm dispatches, physical-action budgets, random
target selection and continue-from-probe control flow. A Qwen gateway preflight
and a real Qwen planner step using archived RGB-D-derived evidence were run
locally. The current local host reports no CUDA devices, so full perception and
Habitat rollout require the DLC PPU runtime.

Job display names deliberately use the `nav-26113-*` convention.

## M0 evaluation

M0 with Qwen 3.7 Max reached 37 successful STOPs on the 100 official Open-Nav
episodes (SR 37%, oracle SR 49%, SPL 26.04%). The evaluated navigation code
is in `code_galbot/spatialvln/`. Select it with `--model qwen3.7-max
--ablation-arm M0` when using `code_galbot/scripts/run_eval.sh`. The episode
list is in `code_galbot/configs/opennav100.json`.

A full run requires the Open-Nav dataset and ground truth, MP3D scenes,
Habitat, perception and waypoint weights, and access to the configured model
endpoint. Pass the dataset and scene paths with `--dataset` and `--scene-root`.
The archived DLC scripts refer to the original cluster and its private job configuration.
