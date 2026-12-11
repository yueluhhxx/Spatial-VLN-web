"""PSP reasoning and independent CSE branches; accepts no benchmark metadata."""
import copy
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, wait


REGIONS = ("front", "left", "back", "right")
MEMORY_MAX_WORDS = 100
MEMORY_MAX_CHARACTERS = 1000
TASK_DONE_TEXT = "ALL TASKS COMPLETE"
TASK_BRANCHES = (("waypoint", "waypoint_tasks", "waypoint_index", "W"),
                 ("region", "region_tasks", "region_index", "R"))


def bounded_memory(value):
    """Bound memory at sentence boundaries, prioritizing its latest facts."""
    text = " ".join(value.split())

    def fits(candidate):
        return (len(candidate.split()) <= MEMORY_MAX_WORDS and
                len(candidate) <= MEMORY_MAX_CHARACTERS)

    if fits(text):
        return text
    sentences = re.split(r"(?<=[.!?;。！？；])\s+", text)
    selected = {}

    def render(parts):
        chunks, previous = [], -1
        for index in sorted(parts):
            if index > previous+1:
                chunks.append("…")
            chunks.append(parts[index])
            previous = index
        return " ".join(chunks)

    # Keep the last sentence first: completed-task facts often occur at the end.
    # Older sentences may be omitted; the ellipsis makes every omitted gap clear.
    for index in reversed(range(len(sentences))):
        trial = dict(selected)
        trial[index] = sentences[index]
        if fits(render(trial)):
            selected = trial
        elif index == len(sentences)-1:
            # A single oversized sentence cannot fit intact. Preserve its suffix,
            # explicitly marked, without inventing a compressed paraphrase.
            suffix = " ".join(sentences[index].split()[-(MEMORY_MAX_WORDS-1):])
            if len(suffix) > MEMORY_MAX_CHARACTERS-2:
                suffix = suffix[-(MEMORY_MAX_CHARACTERS-2):]
                if " " in suffix:
                    suffix = suffix.split(" ", 1)[1]
            return "… "+suffix
    return render(selected)


def progress_index(value, task_count):
    """Legacy numeric validator; v6 progress decisions use task IDs instead."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not re.fullmatch(r"[0-9]+", value):
            return None
        value = int(value)
    if isinstance(value, int) and 0 <= value <= task_count:
        return value
    return None


def task_id_catalog(tasks):
    """Assign exact choice IDs without changing the decomposed task strings."""
    catalog = {}
    for branch, tasks_key, _, prefix in TASK_BRANCHES:
        catalog[branch] = {prefix+str(index): text
                           for index, text in enumerate(tasks[tasks_key])}
        catalog[branch][prefix+"_DONE"] = TASK_DONE_TEXT
    return catalog


def validate_active_tasks(result, catalog):
    """Validate both ID/text pairs atomically; this does not prove completion."""
    active = result.get("active_tasks") if isinstance(result, dict) else None
    evidence = result.get("progress_evidence") if isinstance(result, dict) else None
    progress, errors = {}, {}
    for branch, _, progress_key, prefix in TASK_BRANCHES:
        selected = active.get(branch) if isinstance(active, dict) else None
        if not isinstance(selected, dict):
            errors[branch] = "active_tasks."+branch+" must contain id and task_text."
            continue
        task_id, task_text = selected.get("id"), selected.get("task_text")
        if not isinstance(task_id, str) or task_id not in catalog[branch]:
            errors[branch] = "id must be an exact key from task_catalog."+branch+"."
            continue
        if (not isinstance(task_text, str) or
                " ".join(task_text.split()) != " ".join(catalog[branch][task_id].split())):
            errors[branch] = "task_text must match the selected catalog entry (whitespace normalization only)."
            continue
        branch_evidence = evidence.get(branch) if isinstance(evidence, dict) else None
        if (not isinstance(branch_evidence, dict) or
                any(not isinstance(branch_evidence.get(key), str)
                    for key in ("completion_evidence", "missing_cue"))):
            errors[branch] = "progress_evidence requires string completion_evidence and missing_cue."
            continue
        if task_id == prefix+"_DONE" and not branch_evidence["completion_evidence"].strip():
            errors[branch] = "DONE requires nonempty completion_evidence."
            continue
        # Catalog insertion order is the original task order, with DONE last.
        progress[progress_key] = list(catalog[branch]).index(task_id)
    return (None if errors else progress), errors


def _audit_value(value):
    """Preserve malformed model values in strict-JSON audit records."""
    if isinstance(value, dict):
        return {key: _audit_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_audit_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return copy.deepcopy(value)


def _source_views(evidence):
    """Require the complete sensor namespace before accepting a compact result."""
    views = evidence.get("views") if isinstance(evidence, dict) else None
    if not isinstance(views, list) or len(views) != 12:
        raise ValueError("Expected exactly 12 source views")
    indexed = {}
    for view in views:
        index = view.get("view_index") if isinstance(view, dict) else None
        if (not isinstance(index, int) or isinstance(index, bool) or
                index not in range(12) or index in indexed):
            raise ValueError("Source views must uniquely cover integer indices 0 through 11")
        tags = view.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError("Source RAM tags must be a list of strings")
        indexed[index] = view
    return indexed


def validate_compact_filter(result, source_views):
    """Validate the entire reply before applying any description or tag removal."""
    errors = []
    if not isinstance(result, dict) or set(result) != {"views"}:
        return ["Output must contain only views."]
    views = result["views"]
    if not isinstance(views, list) or len(views) != len(source_views):
        return ["views must contain exactly %d assigned entries." % len(source_views)]
    seen = set()
    for position, view in enumerate(views):
        prefix = "views[%d]: " % position
        if not isinstance(view, dict) or set(view) != {"view_index", "description", "remove_tag_indices"}:
            errors.append(prefix+"required fields are exactly view_index, description, remove_tag_indices.")
            continue
        index = view["view_index"]
        if (not isinstance(index, int) or isinstance(index, bool) or
                index not in source_views or index in seen):
            errors.append(prefix+"view_index must be a unique integer from 0 through 11.")
            continue
        seen.add(index)
        description = view["description"]
        if (not isinstance(description, str) or not description.strip() or
                len(description.split()) > 30):
            errors.append(prefix+"description must contain 1 through 30 whitespace-separated words.")
        removed = view["remove_tag_indices"]
        if not isinstance(removed, list):
            errors.append(prefix+"remove_tag_indices must be a list.")
            continue
        used = set()
        for tag_index in removed:
            if (not isinstance(tag_index, int) or isinstance(tag_index, bool) or
                    not 0 <= tag_index < len(source_views[index].get("tags", [])) or tag_index in used):
                errors.append(prefix+"tag indices must be unique in-range integers, not booleans.")
                break
            used.add(tag_index)
    if seen != set(source_views):
        errors.append("views must cover every assigned index exactly once.")
    return errors


def validate_sparse_filter(result, source_views):
    """Check sparse edits atomically; coverage is a claim, not semantic proof."""
    if set(source_views) != set(range(12)):
        return ["Sparse filtering requires all 12 original source views."]
    if not isinstance(result, dict) or set(result) != {"checked_views", "edits"}:
        return ["Output must contain exactly checked_views and edits."]
    errors = []
    checked = result["checked_views"]
    if (not isinstance(checked, list) or len(checked) != 12
            or any(type(index) is not int or index not in source_views for index in checked)
            or len(set(checked)) != 12):
        errors.append("checked_views must cover all integer view indices 0 through 11 exactly once.")
    edits = result["edits"]
    if not isinstance(edits, list) or len(edits) > len(source_views):
        return errors+["edits must be a list with at most one entry per source view."]
    seen = set()
    allowed = {"view_index", "remove_tags", "description", "reason"}
    for position, edit in enumerate(edits):
        prefix = "edits[%d]: " % position
        if (not isinstance(edit, dict) or "view_index" not in edit
                or not set(edit).issubset(allowed)
                or not ({"remove_tags", "description"} & set(edit))):
            errors.append(prefix+"require view_index and an actual remove_tags or description edit; only optional reason is allowed.")
            continue
        index = edit["view_index"]
        if type(index) is not int or index not in source_views or index in seen:
            errors.append(prefix+"view_index must be a unique source integer, not a boolean.")
            continue
        seen.add(index)
        original = source_views[index]
        if "remove_tags" in edit:
            removed = edit["remove_tags"]
            if (not isinstance(removed, list) or not removed
                    or any(not isinstance(tag, str) or not tag.strip() for tag in removed)
                    or len(set(removed)) != len(removed)
                    or any(tag not in original.get("tags", []) for tag in removed)):
                errors.append(prefix+"remove_tags must be nonempty, unique, nonblank exact strings from this view's RAM tags; omit it when no tags change.")
        if "description" in edit:
            description = edit["description"]
            if not isinstance(description, str) or not 1 <= len(description.split()) <= 30:
                errors.append(prefix+"replacement description must contain 1 through 30 words.")
            elif " ".join(description.split()) == " ".join(original.get("description", "").split()):
                errors.append(prefix+"description must be an actual revision, not the original text or whitespace-only formatting.")
        if "reason" in edit and (not isinstance(edit["reason"], str)
                                 or not 1 <= len(edit["reason"].split()) <= 25):
            errors.append(prefix+"optional reason must contain 1 through 25 words.")
    return errors


def _gate_filtered_doors(filtered):
    """Apply the original final RAM-label gate to the supplied full door list."""
    door_views = set()
    for view in filtered["views"]:
        terms = " ".join(view.get("tags", []))
        if any(term in terms.lower() for term in ("door", "entrance", "entryway")):
            door_views.add(view["view_index"])
    filtered["doors"] = [door for door in filtered.get("doors", [])
                         if door.get("view_index") in door_views]
    return filtered


def validate_partition_filter(result, source_views):
    """Validate retained RAM strings without asking the model to compute indices."""
    if not isinstance(result, dict) or set(result) != {"views"}:
        return ["Output must contain only views."]
    views = result["views"]
    if not isinstance(views, list) or len(views) != len(source_views):
        return ["Return exactly one entry per assigned view."]
    errors, seen = [], set()
    for view in views:
        if not isinstance(view, dict) or set(view) != {"view_index", "description", "tags"}:
            errors.append("Each entry requires exactly view_index, description and tags.")
            continue
        index = view["view_index"]
        if type(index) is not int or index not in source_views or index in seen:
            errors.append("view_index must cover the assigned integer indices once each.")
            continue
        seen.add(index)
        description, tags = view["description"], view["tags"]
        if not isinstance(description, str) or not 1 <= len(description.split()) <= 30:
            errors.append("description must have 1 through 30 words.")
        if (not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags)
                or len(tags) != len(set(tags)) or any(tag not in source_views[index]["tags"] for tag in tags)):
            errors.append("tags must be a unique verbatim subset of this view's original RAM tags.")
    if seen != set(source_views):
        errors.append("Every assigned view must be present exactly once.")
    return errors


def compact_motion(value):
    """Keep measured motion facts while omitting verbose primitive-action lists."""
    if isinstance(value, dict):
        result = {key: compact_motion(item) for key, item in value.items()
                  if key != "primitive_actions"}
        if isinstance(value.get("primitive_actions"), list):
            result["primitive_action_count"] = len(value["primitive_actions"])
        return result
    if isinstance(value, list):
        return [compact_motion(item) for item in value]
    return copy.deepcopy(value)


def decomposition_error(result):
    if not isinstance(result, dict):
        return "Output must be a JSON object."
    for key in ("waypoint_tasks", "region_tasks"):
        values = result.get(key)
        if (not isinstance(values, list) or not values or
                any(not isinstance(value, str) or not value.strip() for value in values)):
            return key+" must be a nonempty list of nonempty strings."
    if not isinstance(result.get("stop_condition"), str) or not result["stop_condition"].strip():
        return "stop_condition must be a nonempty string."
    return None


APPROACH_RULES = """Preserve the instruction's verb and spatial relation exactly.
For NONTERMINAL 'walk towards/approach X', X is a directional/turning landmark;
do not add a requirement to touch its centre, stand underneath it, enter its
room, or cross a new doorway. Use actual approach motion and the observed route
context to judge when the following instructed action becomes applicable.
Seeing X without any required motion does not by itself complete an approach.
Keep 'reach', 'pass', 'enter', and final stopping conditions distinct; they still
require their stated observation/motion evidence. A directional landmark can be
approached within the current room. Region tasks may describe same-room travel;
they must not invent a room transition for every local landmark.
"""


MEMORY_RULES = """Keep each memory field to at most 100 whitespace-separated words
and 1000 Unicode characters. Store only useful observed landmarks and passages,
uncertain connections clearly marked, and completed-subtask facts with evidence.
Prioritize the most recent task-relevant fact. Do not replay primitive turn/move
sequences, copy action logs, or restate odometry numbers; those are provided as
structured authoritative inputs. Reassess stale prose against the latest actual
motion and views instead of copying it unchanged. Do not invent a new fact just
to make the memory different. Do not store a prospective plan as an achieved fact.
"""


def region_of(bearing):
    return REGIONS[int(math.floor((bearing % (2*math.pi) + math.pi/4)/(math.pi/2))) % 4]


def consistent(waypoint, region, tolerance_degrees=15):
    if waypoint == "stop":
        return region == "stop"
    if region not in REGIONS:
        return False
    center = REGIONS.index(region)*math.pi/2
    delta = abs((waypoint["bearing"]-center+math.pi) % (2*math.pi)-math.pi)
    return delta <= math.pi/4 + math.radians(tolerance_degrees) + 1e-10


def align_probe_doors(doors, pose_delta=None):
    """Express observed door centres in the original decision body's frame.

    Both frames use forward/left horizontal coordinates and positive-left
    bearings. The delta is the measured probe pose, not the requested waypoint.
    Missing geometry is omitted; a detected panel is not a navigable target.
    """
    if pose_delta is None:
        return []
    try:
        forward, left, turn = (float(pose_delta[key]) for key in
                               ("forward_m", "left_m", "heading_change_degrees"))
    except (KeyError, TypeError, ValueError):
        raise ValueError("Probe alignment requires measured forward, left and heading deltas")
    if not all(math.isfinite(value) for value in (forward, left, turn)):
        raise ValueError("Probe pose delta must be finite")
    turn = math.radians(turn)
    aligned = []
    for door in doors:
        if not isinstance(door, dict):
            continue
        try:
            bearing, distance = float(door["bearing"]), float(door["distance"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(bearing) or not math.isfinite(distance) or distance <= 0:
            continue
        x = forward + distance*math.cos(turn+bearing)
        y = left + distance*math.sin(turn+bearing)
        radius = math.hypot(x, y)
        if radius < 1e-6:
            continue  # A centre at the origin has no usable bearing.
        result = {key: copy.deepcopy(door[key]) for key in
                  ("confidence", "appearance", "connected_region_evidence") if key in door}
        result.update({"frame": "original_frame", "bearing": math.atan2(y, x),
                       "distance": radius, "source_probe_view_index": door.get("view_index"),
                       "probe_state": door.get("state", "unknown"),
                       "probe_geometry_verified": bool(door.get("geometry_verified", False)),
                       "original_path_traversability": "unverified",
                       "position_evidence": "detected door centre, not a traversable waypoint"})
        aligned.append(result)
    return aligned


def _probe_semantics(evidence):
    """Keep probe descriptions, without exposing their unaligned geometry."""
    views = [{"source_probe_view_index": view.get("view_index"),
              "description": view.get("description", ""), "tags": view.get("tags", [])}
             for view in evidence.get("views", [])]
    source_regions = evidence.get("regions", [])
    if isinstance(source_regions, dict):
        source_regions = [dict(value, region=name) for name, value in source_regions.items()]
    regions = [{"source_probe_region": region.get("region", "unknown"),
                "description": region.get("description", ""), "tags": region.get("tags", [])}
               for region in source_regions]
    return {"frame": "probe_pose", "use": "semantic_only; image and region directions are not original-body bearings",
            "views": copy.deepcopy(views), "regions": copy.deepcopy(regions)}


RULES = """You navigate an unseen indoor environment from a natural-language instruction.
Current action bearings are relative to the CURRENT body heading: 0 front,
+90 left, 180 back, -90 right. View indices increase LEFT every 30 degrees.
Left/right inside an image caption describes that camera image, not the body's
left/right sector. A view's centre bearing is not the bearing of every object
within its 90-degree field of view. Match objects using measured body bearings
when available; do not equate caption directions with candidate angles.
Instruction-relative directions refer to the relevant route segment or landmark
encounter. Use executed turns and current observations to maintain that reference;
do not reinterpret an old 'right' as current-body right after every rotation.
Only observations and past executed actions are evidence. Do not invent rooms,
landmarks, distances, completed subtasks, or observations beyond a doorway.
Visual captions can be uncertain; metric depth and actual movement are authoritative
for immediate clearance. You may backtrack if needed. STOP is a real action.
Stop only when the terminal instruction condition has visible/past evidence.
Never equate seeing a distant target with having reached it. Never repeat a failed
move into an obstacle. Do not infer progress just from the number of steps.
Once a commanded turn has actually been executed, continue its follow-up motion;
do not repeatedly turn again on every observation. Count ordinal junctions from
observed crossings, not reasoning calls. Blocked movement and temporary probing
do not complete route subtasks. Seeing a landmark ahead differs from passing it.
Measured odometry overrides prose memory: a collision can still include partial
movement. There is no door-opening action. A collision alone does not identify
the obstacle as a closed door; use visible evidence and the local controller.
Relative bearings in past prose refer to a past observation pose, not the current
body frame. Re-localize landmarks using current observations before choosing a
direction. A door bounding box can identify a closed door panel; its centre is
not automatically a traversable doorway. Unknown door state is not evidence of
an open connection. Caption-only doorway counts and stair claims can be wrong;
seek agreement with current tags, depth, and observed transitions.
"""


class Planner:
    def __init__(self, client, instruction, parallel=True, compact_filter=False, filter_workers=1,
                 parallel_memory=False, sparse_filter=False, semantic_filter=True,
                 door_evidence=True, region_memory=True):
        if not isinstance(compact_filter, bool):
            raise TypeError("compact_filter must be a boolean")
        if type(filter_workers) is not int or filter_workers not in (1, 4):
            raise ValueError("filter_workers must be 1 or 4")
        if not isinstance(parallel_memory, bool):
            raise TypeError("parallel_memory must be a boolean")
        if not isinstance(sparse_filter, bool):
            raise TypeError("sparse_filter must be a boolean")
        if sparse_filter and (compact_filter or filter_workers != 1):
            raise ValueError("sparse_filter requires compact_filter=False and filter_workers=1")
        self.client, self.instruction, self.parallel = client, instruction, parallel
        self.compact_filter = compact_filter
        self.filter_workers = filter_workers
        self.parallel_memory = parallel_memory
        self.sparse_filter = sparse_filter
        self.semantic_filter = semantic_filter
        self.door_evidence = door_evidence
        self.region_memory = region_memory
        decomposition_input = {"instruction": instruction}
        for attempt in range(2):
            self.tasks = client.json(RULES + APPROACH_RULES + """Decompose the instruction into ordered local
action/landmark subtasks and region/transition subtasks. Preserve left/right,
ordinal turns, distances, and the final stopping condition. Do not strengthen
an approach verb into arrival or entry. Each task needs a completion cue from
the instruction's route context; a broad traversal task must not indefinitely
hide the following landmark or ordinal-turn task. Region tasks may remain in
the same room when no crossing was instructed. Every task string must be a
self-contained imperative containing the instructed action and its landmark or
spatial relation; never return a bare landmark, noun-only shorthand, or an
unordered keyword list. Output
{waypoint_tasks:[string],region_tasks:[string],stop_condition:string}.""",
                                     decomposition_input, "decompose", 800)
            error = decomposition_error(self.tasks)
            if error is None:
                break
            decomposition_input["format_error"] = error+" Return the complete required schema."
        else:
            raise ValueError("Instruction decomposition schema invalid after 2 attempts: "+error)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.filter_pool = None
        self._closed = False
        self.memory = {"regions": ("At the starting pose." if region_memory else
                                   "No persistent region-transition memory."),
                       "waypoints": "No movement yet."}
        self.progress = {"waypoint_index": 0, "region_index": 0}
        self.completion_streak = 0
        self.history = []
        self.progress_audit = []
        self.filter_audit = []
        self.odometry = {"navigation_distance_m":0.0,"physical_distance_m":0.0,
                         "heading_from_start_degrees":0.0}
        self.last_step = None

    def close(self):
        self._closed = True
        try:
            if getattr(self, "pool", None) is not None:
                self.pool.shutdown(wait=True)
        finally:
            if getattr(self, "filter_pool", None) is not None:
                self.filter_pool.shutdown(wait=True)

    def _filter_observation(self, evidence):
        """Run one PSP filter/gate stage without changing memory or progress."""
        if not self.semantic_filter:
            return _gate_filtered_doors(copy.deepcopy(evidence))
        if getattr(self, "sparse_filter", False):
            if getattr(self, "compact_filter", False) or getattr(self, "filter_workers", 1) != 1:
                raise ValueError("sparse_filter requires compact_filter=False and filter_workers=1")
            return self._sparse_filter_observation(evidence)
        if getattr(self, "filter_workers", 1) == 4 and not getattr(self, "compact_filter", False):
            return self._parallel_full_filter_observation(evidence)
        if self.compact_filter:
            if getattr(self, "filter_workers", 1) == 4:
                return self._parallel_compact_filter_observation(evidence)
            return self._compact_filter_observation(evidence)
        return self._full_filter_observation(evidence)

    def _full_filter_observation(self, evidence):
        """The unchanged v6 full-tag protocol, also used as compact fallback."""
        # E_filt depends only on current view/region semantics. Memory and
        # progress are not generated until the final doorway gate has run.
        data = {"evidence": {key:copy.deepcopy(evidence[key])
                             for key in ("views", "regions") if key in evidence}}
        result = self.client.json(RULES + """Act only as the PSP consistency filter.
Compare each view's tags AND
description with its corresponding regional evidence. Filtered tags must be an
exact subset of that view's original RAM tags, copied verbatim; do not promote
caption-only objects into RAM labels. Remove contradictions;
absence from a wider region alone does not disprove a small visible object.
Keep uncertainty explicit. Do not update memory, progress, or doorway state.
Output only {views:[{view_index:int,description:string,tags:[string]}]}.
Include all 12 views, each description <=30 words.""",
                                  data, "filter", 2300)
        original = {int(v["view_index"]): v for v in evidence["views"]}
        filtered = copy.deepcopy(evidence)
        updates = {}
        result_views = result.get("views")
        if not isinstance(result_views, list):
            result_views = []
        for v in result_views:
            if (isinstance(v, dict) and isinstance(v.get("view_index"), int)
                    and not isinstance(v["view_index"], bool) and v["view_index"] in original):
                updates[v["view_index"]] = v
        for v in filtered["views"]:
            u = updates.get(v["view_index"], {})
            if isinstance(u.get("description"), str) and u["description"].strip():
                v["description"] = u["description"]
            if isinstance(u.get("tags"), list):
                retained = {t.strip().casefold() for t in u["tags"] if isinstance(t,str)}
                v["tags"] = [t for t in original[v["view_index"]].get("tags",[])
                             if t.strip().casefold() in retained]
        # Grounding is computed speculatively on the GPU; final connectivity
        # cues still have to pass the filtered semantic gate.
        return _gate_filtered_doors(filtered)

    def _record_filter_audit(self, audit):
        record = _audit_value(dict(audit, sequence=len(self.filter_audit)))
        self.filter_audit.append(record)
        audit_path = getattr(self.client, "audit_path", None)
        if audit_path is not None:
            with audit_path.with_name("filter_audit.jsonl").open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")

    def _sparse_filter_observation(self, evidence):
        """Preserve unchanged evidence exactly; accept only fully validated edits."""
        source_views = _source_views(evidence)
        if any(not isinstance(view.get("description"), str) or not view["description"].strip()
               for view in source_views.values()):
            raise ValueError("Sparse filtering requires a nonempty description for every source view")
        regions = evidence.get("regions")
        if isinstance(regions, dict):
            names = list(regions)
        elif isinstance(regions, list):
            names = [region.get("region") if isinstance(region, dict) else None for region in regions]
        else:
            names = []
        if (len(names) != 4 or any(not isinstance(name, str) for name in names)
                or set(names) != set(REGIONS)):
            raise ValueError("Sparse filtering requires all four source regions exactly once")
        data = {"evidence": {key: copy.deepcopy(evidence[key]) for key in ("views", "regions")}}
        prompt = RULES + """Act only as the PSP consistency filter. Check the tags AND
description of EVERY one of the 12 views against its corresponding regional
evidence, using all 12 views and all four regions as context. The sparse output
does not permit skipping any view or comparison. Remove clear contradictions;
absence from a wider region alone does not disprove a small visible object.
Keep uncertainty explicit: uncertain captions are not definitive negative
evidence, and do not turn uncertain claims into definite observations.
Return edits only for actual contradictions needing tag removal or description
revision. Preserve each unchanged view's tags AND description verbatim, even if
its original description exceeds 30 words. Do not shorten, rephrase or reformat
consistent descriptions just to produce an edit. If only its description
contradicts the evidence, revise the description while retaining all tags.
Do not add or rename RAM labels or promote caption-only objects into RAM tags.
remove_tags lists exact original tag STRINGS to REMOVE, never positions or
indices; omit it when no tag is removed. A genuine contradiction may require
removing all tags. An optional replacement description must contain 1 through
30 words; omit it when unchanged. Each edit must actually change tags or text.
Do not update memory, progress or doorway state. Output only
{checked_views:[int],edits:[{view_index:int,remove_tags?:[string],description?:string,reason?:string}]}.
checked_views must list all indices 0 through 11 exactly once after checking
them. edits may be empty when no contradictions require changes; at most one
edit per view. Optional reason is 1 through 25 words identifying the conflicting
supplied evidence, never just an object's absence from a regional caption.
No unknown fields, duplicate indices or tags, booleans, blank values, invented
tags, empty remove_tags or no-op edits. Do not include unchanged descriptions."""
        attempts = []
        for attempt in range(2):
            try:
                result = self.client.json(prompt, data, "filter_sparse", 1200)
            except Exception as error:
                self._record_filter_audit({"protocol": "sparse_filter_v1", "status": "request_error",
                                           "attempts": attempts, "error_type": type(error).__name__})
                raise
            errors = validate_sparse_filter(result, source_views)
            attempts.append({"attempt": attempt+1, "valid": not errors,
                             "response": _audit_value(result), "errors": errors})
            if not errors:
                filtered = copy.deepcopy(evidence)
                updates = {edit["view_index"]: edit for edit in result["edits"]}
                for view in filtered["views"]:
                    update = updates.get(view["view_index"], {})
                    if "remove_tags" in update:
                        removed = set(update["remove_tags"])
                        view["tags"] = [tag for tag in view.get("tags", []) if tag not in removed]
                    if "description" in update:
                        view["description"] = update["description"]
                self._record_filter_audit({"protocol": "sparse_filter_v1", "status": "accepted",
                                           "attempts": attempts})
                return _gate_filtered_doors(filtered)
            data = copy.deepcopy(data)
            data["format_error"] = ("Invalid sparse filter schema: "+json.dumps(errors)
                                    +" Return the complete checked_views and edits schema.")
        try:
            filtered = self._full_filter_observation(evidence)
        except Exception as error:
            self._record_filter_audit({"protocol": "sparse_filter_v1", "status": "fallback_error",
                                       "attempts": attempts, "fallback": "full_v6",
                                       "error_type": type(error).__name__})
            raise
        self._record_filter_audit({"protocol": "sparse_filter_v1", "status": "fallback_full_v6",
                                   "attempts": attempts, "fallback": "full_v6"})
        return filtered

    def _compact_filter_observation(self, evidence):
        source_views = _source_views(evidence)
        data = {"evidence": {key:copy.deepcopy(evidence[key])
                             for key in ("views", "regions") if key in evidence}}
        prompt = RULES + """Act only as the PSP consistency filter. Check the tags AND
description of EVERY one of the 12 views against its corresponding regional
evidence; a shorter output does not permit skipping a view or this comparison.
Remove clear contradictions, but absence from a wider region alone does not
disprove a small visible object. Keep uncertainty explicit. For each view return
a nonempty filtered description of at most 30 words, even when tags are unchanged.
Do not add or rename RAM labels. Instead of repeating retained tag strings,
return remove_tag_indices: the zero-based positions to REMOVE from that view's
original tags list. An empty list retains every original tag. Do not confuse a
tag's position with view_index. Do not update memory, progress, or doorway state.
Output only {views:[{view_index:int,description:string,remove_tag_indices:[int]}]}.
Return exactly 12 entries covering indices 0 through 11 once each, with exactly
these fields. No booleans, repeated indices, unknown fields, or empty descriptions."""
        attempts = []
        for attempt in range(2):
            try:
                result = self.client.json(prompt, data, "filter_compact", 1200)
            except Exception as error:
                self._record_filter_audit({"protocol": "compact_filter_v1", "status": "request_error",
                                           "attempts": attempts, "error_type": type(error).__name__})
                raise
            errors = validate_compact_filter(result, source_views)
            attempts.append({"attempt": attempt+1, "valid": not errors,
                             "response": _audit_value(result), "errors": errors})
            if not errors:
                updates = {view["view_index"]:view for view in result["views"]}
                filtered = copy.deepcopy(evidence)
                for view in filtered["views"]:
                    update = updates[view["view_index"]]
                    removed = set(update["remove_tag_indices"])
                    view["description"] = update["description"]
                    view["tags"] = [tag for index,tag in enumerate(view.get("tags", [])) if index not in removed]
                self._record_filter_audit({"protocol": "compact_filter_v1", "status": "accepted",
                                           "attempts": attempts})
                return _gate_filtered_doors(filtered)
            data = copy.deepcopy(data)
            data["format_error"] = "Invalid compact filter schema: "+json.dumps(errors)+" Return the complete required schema."
        try:
            filtered = self._full_filter_observation(evidence)
        except Exception as error:
            self._record_filter_audit({"protocol": "compact_filter_v1", "status": "fallback_error",
                                       "attempts": attempts, "fallback": "full_v6",
                                       "error_type": type(error).__name__})
            raise
        self._record_filter_audit({"protocol": "compact_filter_v1", "status": "fallback_full_v6",
                                   "attempts": attempts, "fallback": "full_v6"})
        return filtered

    def _parallel_compact_filter_observation(self, evidence):
        return self._parallel_filter_observation(evidence, compact=True)

    def _parallel_full_filter_observation(self, evidence):
        return self._parallel_filter_observation(evidence, compact=False)

    def _parallel_filter_observation(self, evidence, compact):
        originals = _source_views(evidence)
        context = {key: copy.deepcopy(evidence[key]) for key in ("views", "regions") if key in evidence}
        groups = ((11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10))
        prompt = RULES + """Act only as the PSP consistency filter for assigned_view_indices.
All 12 views and all regions are supplied as context. Compare the tags AND
description of EACH assigned view with its corresponding regional evidence.
Remove clear contradictions; absence from a wider region alone does not disprove
a small visible object. Keep uncertainty explicit. Return a nonempty filtered
description of at most 30 words for every assigned view. Do not add or rename RAM
labels. remove_tag_indices lists zero-based positions to REMOVE from that view's
original tags; [] retains all tags. Tag positions are not view indices.
Do not change memory, progress or doorway state. Return only
{views:[{view_index:int,description:string,remove_tag_indices:[int]}]}.
Cover exactly the three assigned_view_indices once each. Do not return other
views, unknown fields, booleans, duplicate indices, or empty descriptions."""
        if not compact:
            prompt = RULES + """Act only as the PSP consistency filter.
Compare each assigned view's tags AND description with its corresponding regional
evidence. All 12 views and all four regions are supplied as context. Filtered tags
must be an exact subset of that view's original RAM tags, copied verbatim; do not
promote caption-only objects into RAM labels. Remove contradictions; absence
from a wider region alone does not disprove a small visible object.
Keep uncertainty explicit. Do not update memory, progress, or doorway state.
Output only {views:[{view_index:int,description:string,tags:[string]}]}.
Include exactly the three assigned_view_indices once each, each description
1 through 30 words. Return retained tag strings, never tag positions or indices.
Do not return other views, unknown fields, duplicate tags, or empty descriptions."""
        validator = validate_compact_filter if compact else validate_partition_filter

        def part(indices):
            data = {"evidence": copy.deepcopy(context), "assigned_view_indices": list(indices)}
            subset = {index: originals[index] for index in indices}
            attempts = []
            for attempt in range(2):
                try:
                    response = self.client.json(prompt, data,
                                                "filter_compact_part" if compact else "filter_part",
                                                400 if compact else 800)
                except Exception as error:
                    return None, {"indices": list(indices), "attempts": attempts,
                                  "error_type": type(error).__name__}, error
                errors = validator(response, subset)
                attempts.append({"attempt": attempt+1, "valid": not errors,
                                 "response": _audit_value(response), "errors": errors})
                if not errors:
                    return response["views"], {"indices": list(indices), "attempts": attempts}, None
                data = copy.deepcopy(data)
                data["format_error"] = "Invalid assigned-view schema: "+json.dumps(errors)
            return None, {"indices": list(indices), "attempts": attempts}, None

        # Join every request, including on errors, before exposing any output or
        # entering memory. Worker threads never mutate planner state or audit.
        if getattr(self, "_closed", False):
            raise RuntimeError("Planner is closed")
        if getattr(self, "filter_pool", None) is None:
            self.filter_pool = ThreadPoolExecutor(max_workers=4)
        futures = [self.filter_pool.submit(part, indices) for indices in groups]
        # A persistent executor has no per-call context-manager shutdown. Join
        # first even if an unexpected validator/worker exception will be raised.
        wait(futures)
        parts = [future.result() for future in futures]
        audit = {"protocol": "parallel_compact_filter_v1" if compact else "parallel_full_filter_v1",
                 "parts": [value[1] for value in parts]}
        errors = [value[2] for value in parts if value[2] is not None]
        if errors:
            self._record_filter_audit(dict(audit, status="request_error"))
            raise errors[0]
        if any(value[0] is None for value in parts):
            try:
                filtered = self._full_filter_observation(evidence)
            except Exception as error:
                self._record_filter_audit(dict(audit, status="fallback_error",
                                              error_type=type(error).__name__, fallback="full_v6"))
                raise
            self._record_filter_audit(dict(audit, status="fallback_full_v6", fallback="full_v6"))
            return filtered
        response = {"views": [view for value in parts for view in value[0]]}
        if validator(response, originals):
            raise RuntimeError("Parallel filter partition failed full-view validation")
        filtered = copy.deepcopy(evidence)
        updates = {view["view_index"]: view for view in response["views"]}
        for view in filtered["views"]:
            update = updates[view["view_index"]]
            view["description"] = update["description"]
            if compact:
                removed = set(update["remove_tag_indices"])
                view["tags"] = [tag for index, tag in enumerate(view.get("tags", [])) if index not in removed]
            else:
                retained = set(update["tags"])
                view["tags"] = [tag for tag in view.get("tags", []) if tag in retained]
        self._record_filter_audit(dict(audit, status="accepted"))
        return _gate_filtered_doors(filtered)

    def combine_filtered_observation(self, full_evidence, prefiltered):
        """Join same-observation early filtering with final perception results.

        The caller must supply this observation's completed filter output.
        Structural/RAM checks cannot prove its semantic origin or correctness.
        Only descriptions and original-RAM subsets are accepted; full metadata,
        regions, occupancy and the full final door list remain authoritative.
        """
        originals = _source_views(full_evidence)
        filtered_views = _source_views(prefiltered)
        for index, view in filtered_views.items():
            description = view.get("description")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("Prefiltered descriptions must be nonempty strings")
            if "tags" not in view:
                raise ValueError("Every prefiltered view must explicitly contain tags")
            remaining = list(originals[index].get("tags", []))
            for tag in view.get("tags", []):
                if tag not in remaining:
                    raise ValueError("Prefiltered tags must be a multiset subset of original RAM labels")
                remaining.remove(tag)
        combined = copy.deepcopy(full_evidence)
        for view in combined["views"]:
            selected = filtered_views[view["view_index"]]
            view["description"] = selected["description"]
            view["tags"] = copy.deepcopy(selected.get("tags", []))
        return _gate_filtered_doors(combined)

    def _update_memories(self, memory_data):
        """Return joined expert replies without accepting or changing memory.

        The caller owns bounded acceptance and the later progress request. The
        persistent W/R pool is reused only after the previous phase has joined.
        """
        if not getattr(self, "parallel_memory", False):
            return self.client.json(RULES + APPROACH_RULES + MEMORY_RULES + """Update the two
spatial memories independently in one response. E_mem updates memory.regions
from region_memory.previous_memory, its current regional evidence, and its
final doorway evidence. E_his updates memory.waypoints from
waypoint_memory.previous_memory, its current filtered view evidence, and its
final doorway evidence. Each update may use the shared actual motion facts;
neither update should depend on the other newly generated memory.
The supplied doorway lists have already passed the code's filtered RAM gate.
Do not restore a removed detection or infer a new open connection from a caption.
A region visible beyond a door has not been visited. Preserve uncertainty.
Current observation-grounded tags and actual motion override stale negative
memory: remove an old 'not observed' claim when the landmark is now supported.
Do not erase supported completion facts merely because older prose says
incomplete. Record observed approach, turns, crossings, and following landmarks
as evidence without inventing a plan or updating subtask indices.
Return {memory:{regions:string,waypoints:string},current_region:string}.
Each memory <=100 words and <=1000 characters; no primitive-action retelling.
Do not return progress or views.""", memory_data, "memory", 800)
        common_prompt = RULES + APPROACH_RULES + MEMORY_RULES + """Each update may use the
shared actual motion facts. Use only this memory's previous value and supplied
evidence; do not generate or depend on the other spatial memory.
The supplied doorway lists have already passed the code's filtered RAM gate.
Do not restore a removed detection or infer a new open connection from a caption.
A region visible beyond a door has not been visited. Preserve uncertainty.
Current observation-grounded tags and actual motion override stale negative
memory: remove an old 'not observed' claim when the landmark is now supported.
Do not erase supported completion facts merely because older prose says
incomplete. Record observed approach, turns, crossings, and following landmarks
as evidence without inventing a plan or updating subtask indices.
Each memory <=100 words and <=1000 characters; no primitive-action retelling.
Do not return progress or views.
"""
        branches = (
            ("region_memory", ("regions", "doors"), "memory_region",
             "Update only E_mem, the regional spatial memory, from previous_memory, "
             "current regional evidence and final doorway evidence. "
             "Return {memory:string,current_region:string}."),
            ("waypoint_memory", ("views", "doors"), "memory_waypoint",
             "Update only E_his, the waypoint spatial memory, from previous_memory, "
             "current filtered view evidence and final doorway evidence. "
             "Return only {memory:string}."),
        )
        futures = []
        for field, evidence_keys, stage, branch_prompt in branches:
            source = memory_data[field]
            data = {key: copy.deepcopy(memory_data[key]) for key in (
                "authoritative_odometry", "executed_motion_since_last_observation", "recent_actions")
                    if key in memory_data}
            data.update({"previous_memory": copy.deepcopy(source["previous_memory"]),
                         "evidence": {key: copy.deepcopy(source["evidence"][key])
                                      for key in evidence_keys if key in source["evidence"]}})
            futures.append(self.pool.submit(self.client.json, common_prompt + branch_prompt,
                                            data, stage, 400))
        # A failed request must not let its sibling leak into progress or a
        # later step. Join both before raising the original future exception.
        # Neither worker reads or mutates any live planner memory/progress.
        wait(futures)
        responses = [future.result() for future in futures]
        responses = [value if isinstance(value, dict) else {} for value in responses]
        return {"memory": {"regions": responses[0].get("memory"),
                           "waypoints": responses[1].get("memory")},
                "current_region": responses[0].get("current_region")}

    def prepare(self, evidence, motion, prefiltered=None):
        previous_progress = copy.deepcopy(self.progress)
        previous_memory = copy.deepcopy(self.memory)
        for key in ("physical_distance_m","heading_from_start_degrees"):
            if key in motion:
                self.odometry[key] = motion[key]
        filtered = (self._filter_observation(evidence) if prefiltered is None else
                    self.combine_filtered_observation(evidence, prefiltered))
        if not self.door_evidence:
            filtered["doors"] = []
        # E_mem and E_his have no dependency on each other's newly generated
        # output. Batch their two independent updates after C_t is final.
        motion_context = {"authoritative_odometry": copy.deepcopy(self.odometry),
                          "executed_motion_since_last_observation": compact_motion(motion),
                          "recent_actions": compact_motion(self.history[-6:])}
        memory_data = copy.deepcopy(motion_context)
        memory_data.update({
            "region_memory": {"previous_memory": previous_memory["regions"],
                              "evidence": {key:copy.deepcopy(filtered[key])
                                           for key in ("regions", "doors") if key in filtered}},
            "waypoint_memory": {"previous_memory": previous_memory["waypoints"],
                                "evidence": {key:copy.deepcopy(filtered[key])
                                             for key in ("views", "doors") if key in filtered}},
        })
        memory_result = self._update_memories(memory_data)
        result_memory = memory_result.get("memory")
        if not isinstance(result_memory, dict):
            result_memory = {}
        for key in ("regions", "waypoints"):
            value = result_memory.get(key)
            if key == "regions" and not self.region_memory:
                self.memory[key] = "No persistent region-transition memory."
            elif isinstance(value, str) and value.strip():
                self.memory[key] = bounded_memory(value)
        # E_prog consumes the accepted, bounded h_t values from the completed
        # memory request, never h_(t-1) disguised as simultaneous output.
        catalog = task_id_catalog(self.tasks)
        previous_active_tasks = {}
        for branch, _, progress_key, _ in TASK_BRANCHES:
            task_id = list(catalog[branch])[previous_progress[progress_key]]
            previous_active_tasks[branch] = {"id": task_id, "task_text": catalog[branch][task_id]}
        progress_data = copy.deepcopy(motion_context)
        progress_data.update({"instruction": self.instruction, "subtasks": copy.deepcopy(self.tasks),
                              "task_catalog": catalog, "previous_active_tasks": previous_active_tasks,
                              "memory": copy.deepcopy(self.memory),
                              "evidence": {key:copy.deepcopy(filtered[key]) for key in
                                           ("views", "regions", "doors", "occupancy") if key in filtered}})
        progress_prompt = RULES + APPROACH_RULES + """Act only as the progress expert after
current evidence was prepared and both memories
were updated. The supplied memory fields are the accepted new memories for this
step. Select the next incomplete task at each scale by choosing an EXACT ID
from task_catalog.waypoint or task_catalog.region and copying its associated
task_text verbatim. These IDs are enum choices, not numbers to calculate.
Re-evaluate the active
task against the latest actual motion, current landmark observations, updated
memories, and next instructed action. Previous active tasks are not proof that nothing
has changed. Current observation-grounded tags and actual motion override stale
negative memory; do not erase supported completion because older prose says
incomplete. A following landmark can support the applicability of the next
instructed action when the preceding approach/turn also has motion evidence;
it does not automatically complete a task. A completed instructed turn is not
undone by later steering or camera rotations. Advance only with evidence matching
the task's actual wording; otherwise keep its ID. Never advance merely from
time, distance, or action count. Do not rewrite views, doorway states, or memory.
W_DONE and R_DONE mean all tasks in that branch are complete; copy the catalog's
fixed sentinel text and supply nonempty observed completion evidence. DONE does
not itself call STOP or relax the final stopping condition. If any task remains,
select its task ID. Do not output numeric progress indices or a second free-text
next_active_task that could contradict the selected ID/text pair.
Output {active_tasks:{waypoint:{id:string,task_text:string},region:{id:string,task_text:string}},
progress_evidence:{waypoint:{completion_evidence:string,missing_cue:string},
region:{completion_evidence:string,missing_cue:string}}}.
Each evidence branch <=40 words in total. State observed completion evidence
and any missing cue for the selected task. Never fabricate evidence to fill a field."""
        schema_attempts = []
        accepted_progress = None
        for attempt in range(2):
            result = self.client.json(progress_prompt, progress_data, "progress", 650)
            accepted_progress, errors = validate_active_tasks(result, catalog)
            response = result if isinstance(result, dict) else {}
            schema_attempts.append({"attempt": attempt+1, "valid": accepted_progress is not None,
                                    "active_tasks": _audit_value(response.get("active_tasks")),
                                    "ignored_numeric_progress": _audit_value(response.get("progress")),
                                    "progress_evidence": _audit_value(response.get("progress_evidence")),
                                    "errors": errors})
            if accepted_progress is not None:
                self.progress.update(accepted_progress)
                all_done = all(
                    self.progress[progress_key] == len(self.tasks[tasks_key])
                    for _, tasks_key, progress_key, _ in TASK_BRANCHES)
                self.completion_streak = self.completion_streak+1 if all_done else 0
                break
            progress_data = copy.deepcopy(progress_data)
            progress_data["format_error"] = ("Invalid active-task schema: "+json.dumps(errors)+
                " Return both complete branches using exact catalog IDs and matching task_text. "
                "Only correct the schema; do not invent completion evidence.")
        audit_fields = {}
        active = response.get("active_tasks")
        for branch, _, key, _ in TASK_BRANCHES:
            raw = active.get(branch) if isinstance(active, dict) else None
            audit_fields[key] = {
                "raw_value": _audit_value(raw),
                "raw_type": type(raw).__name__,
                "status": "accepted_task_id" if accepted_progress is not None else "invalid_preserved",
                "reason": errors.get(branch, "Both branches must validate before either updates.")
                          if accepted_progress is None else None,
                "previous": previous_progress[key], "used": self.progress[key],
            }
        audit = {"sequence": len(self.progress_audit), "fields": audit_fields,
                 "expert_stages": (["filter", "memory_region", "memory_waypoint", "progress"]
                                   if getattr(self, "parallel_memory", False) else
                                   ["filter", "memory", "progress"]),
                 "task_catalog": catalog, "previous_active_tasks": previous_active_tasks,
                 "schema_valid": accepted_progress is not None, "schema_attempts": schema_attempts,
                 "validation_errors": errors,
                 "ignored_numeric_progress": _audit_value(response.get("progress")),
                 "model_progress_evidence": _audit_value(response.get("progress_evidence")),
                 "previous_memory": previous_memory, "returned_memory": copy.deepcopy(result_memory),
                 "stored_memory": copy.deepcopy(self.memory),
                 "authoritative_odometry": copy.deepcopy(self.odometry),
                 "executed_motion": compact_motion(motion),
                 "current_observations": [{"view_index": view["view_index"],
                                            "description": view.get("description", "")} 
                                           for view in filtered["views"]]}
        if accepted_progress is None:
            # A malformed response cannot reconfirm a stale DONE state.
            self.completion_streak = 0
        audit["completion_streak"] = self.completion_streak
        self.progress_audit.append(audit)
        audit_path = getattr(self.client, "audit_path", None)
        if audit_path is not None:
            with audit_path.with_name("progress_audit.jsonl").open("a") as handle:
                handle.write(json.dumps(audit, ensure_ascii=False, allow_nan=False)+"\n")
        current_region = memory_result.get("current_region")
        filtered["current_region"] = current_region if isinstance(current_region, str) else "unknown"
        return filtered

    def _base(self):
        return {"instruction": self.instruction, "subtasks": self.tasks,
                "progress": self.progress, "memory": self.memory,
                "stop_condition": self.tasks["stop_condition"],
                "completion_confirmation_steps": self.completion_streak,
                "completion_confirmed": self.completion_streak >= 2,
                "authoritative_odometry": self.odometry,
                "recent_actions": compact_motion(self.history[-8:])}

    def waypoint(self, evidence, candidates, extra=None):
        data = self._base()
        data.update({"views": evidence["views"], "doors": evidence.get("doors", []),
                     "candidates": candidates, "probe_evidence": extra,
                     "valid_actions": [w["id"] for w in candidates] + ["stop"]})
        for attempt in range(2):
            response = self.client.json(RULES + APPROACH_RULES + """Choose the waypoint best advancing
the current LOCAL action/landmark subtask. Candidate descriptions refer to their
representative view. Match turn direction in the instruction to the current
orientation and actual movement history. Prefer an unvisited feasible candidate
when the same instruction-relevant scene is repeated without progress.
completion_confirmed means the observation-grounded progress expert marked both
task branches complete in two consecutive observations. When true, choose stop
if current evidence remains compatible with stop_condition; do not keep moving
merely to find a better landmark. Choose a corrective waypoint only when current
evidence explicitly contradicts the final condition.
For final 'near/beside/in front of' conditions, stop at a suitable nearby visible
location; do not cross the target or walk through a wall. STOP is valid even when
other waypoints exist. Return {action:one valid action ID or "stop",
evidence:string,confidence:number}. Evidence <=60 words citing actual observations.""",
                                        data, "waypoint_rethink" if extra else "waypoint", 400)
            action = str(response.get("action", ""))
            if action in data["valid_actions"]:
                response["action"] = action
                return response
            data["format_error"] = "Previous action invalid. Choose exactly one of valid_actions."
        raise ValueError("Waypoint expert returned invalid action twice")

    def region(self, evidence):
        data = self._base()
        data.update({"regions": evidence["regions"], "doors": evidence.get("doors", []),
                     "valid_actions": list(REGIONS)+["stop"]})
        for attempt in range(2):
            result = self.client.json(RULES + APPROACH_RULES + """Independently choose the directional region
best advancing the current REGION/TRANSITION subtask. Do not choose a waypoint.
Front spans -45..45 degrees, left 45..135, back 135..225, right 225..315.
completion_confirmed means both task branches were observed complete twice. When
true, choose stop if current evidence remains compatible with stop_condition;
continue only when current evidence explicitly contradicts the final condition.
Output {action:"front"|"left"|"back"|"right"|"stop",evidence:string,confidence:number}.
Evidence <=60 words. Use stop only if the final stopping condition is fulfilled.""",
                                      data, "region", 400)
            if result.get("action") in list(REGIONS)+["stop"]:
                return result
            data["format_error"] = "Previous region invalid. Choose exactly one of valid_actions."
        raise ValueError("Region expert returned invalid region twice")

    def decide(self, evidence, candidates):
        if self.parallel:
            w = self.pool.submit(self.waypoint, evidence, candidates)
            r = self.pool.submit(self.region, evidence)
            wp, region = w.result(), r.result()
        else:
            wp, region = self.waypoint(evidence, candidates), self.region(evidence)
        selected = "stop" if wp["action"] == "stop" else next(
            c for c in candidates if c["id"] == wp["action"])
        conflict = not consistent(selected, region["action"])
        return {"waypoint": wp, "region": region, "conflict": conflict}

    def exploration_region(self, evidence, decision):
        data = self._base()
        data.update({"regions": evidence["regions"], "decisions": decision,
                     "doors": evidence.get("doors", [])})
        result = self.client.json(RULES + """The independent waypoint and region
experts disagree. Select the directional region whose inspection would best
resolve the disagreement. Return {region:"front"|"left"|"back"|"right",evidence:string}.
Use only supplied evidence, <=50 words.""", data, "explore", 300)
        if result.get("region") not in REGIONS:
            raise ValueError("Exploration expert returned invalid region")
        return result

    def fuse_probe(self, original, probe_evidence, probe, outbound, returned, pose_delta=None,
                   prefiltered=None):
        # PSP applies to the newly acquired observation as well. Probe filtering
        # must not advance route progress or bypass the final semantic door gate.
        probe_evidence = (self._filter_observation(probe_evidence) if prefiltered is None else
                          self.combine_filtered_observation(probe_evidence, prefiltered))
        if not self.door_evidence:
            probe_evidence["doors"] = []
        data = self._base()
        fields = ("views","regions","doors","occupancy")
        semantics = _probe_semantics(probe_evidence)
        doors = align_probe_doors(probe_evidence.get("doors", []), pose_delta)
        data.update({"original_pose_evidence": {k:original[k] for k in fields if k in original},
                     "probe_pose_semantic_evidence": semantics,
                     "probe_doors_in_original_frame": doors,
                     "measured_probe_pose_delta": pose_delta,
                     "probe_target_in_original_frame": probe, "outbound_motion": compact_motion(outbound),
                     "return_motion": compact_motion(returned)})
        result = self.client.json(RULES + MEMORY_RULES + """Fuse new PSP evidence acquired during a
temporary out-and-back inspection. The agent has now returned to the original
decision pose. The probe's image directions are relative to the heading after
outbound motion, not to the original pose. Keep the original view and candidate
coordinates intact. Probe views and regions are semantic evidence only: their
image left/right and region names must not be used as original candidate angles.
Only probe_doors_in_original_frame contains transformed metric door coordinates;
these use the actual measured outbound pose, including both rotation and translation.
A transformed detection centre may be a door panel, not a passage or a waypoint.
Probe-local open geometry does not prove a clear path from the original pose.
If transformed door coordinates are absent, do not infer them from the requested
probe target. Resolve contradictions only where the two observations
actually overlap. The inspected region was temporarily visited, not permanent
route progress. Update both region-transition memory and waypoint memory with
observed facts; preserve the previously active subtask indices.
Return {memory:{regions:string,waypoints:string},
probe_summary:string,confirmed_connections:[string],remaining_uncertainties:[string]}.
Each memory <=100 words; summary <=100 words. Never invent a hidden connection.""",
                                  data, "probe_fusion", 850)
        probe_memory = result.get("memory", {})
        if not isinstance(probe_memory, dict):
            probe_memory = {}
        for key in ("regions", "waypoints"):
            value = probe_memory.get(key)
            if key == "regions" and not self.region_memory:
                self.memory[key] = "No persistent region-transition memory."
            elif isinstance(value, str) and value.strip():
                self.memory[key] = bounded_memory(value)
                probe_memory[key] = self.memory[key]
        return {"context": "Physical return completed. probe_doors uses original_frame coordinates only; detected door centres are not traversable waypoints. probe_views/probe_regions are probe-pose semantic evidence only: image left/right and region names cannot be compared to original candidate bearings.",
                "probe_target": probe, "outbound_motion": compact_motion(outbound),
                "return_motion": compact_motion(returned), "fusion": result,
                "measured_probe_pose_delta": pose_delta,
                "probe_semantic_frame": semantics["frame"],
                "probe_views": semantics["views"],
                "probe_regions": semantics["regions"],
                "probe_doors": doors}

    def remember_action(self, action, motion):
        self.odometry["navigation_distance_m"] = round(self.odometry["navigation_distance_m"]+
                                                       float(motion.get("actual_distance",0)),3)
        self.history.append({"action": action, "motion": motion})
