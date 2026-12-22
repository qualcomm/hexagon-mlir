# ===- process_lwp.py -------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import json
import csv
import sys
from collections import defaultdict, Counter
import re
import subprocess
import os
import glob

# A ceiling this small cannot be a real per-ID cap (LWP_MAX_RECORDS is 4096 in
# prof_utils.cc). Without this floor, two small/unrelated ids that happen to
# stop at the same tiny hook count can be mistaken for a capped id, which then
# marks them at_cap and wipes their scope in _scope_to_complete_visits.
MIN_PLAUSIBLE_CAP_HOOKS = 1024


def fmt_parents(values):
    """parent-id column: '2', '2, 3, 5', or '-' when unavailable."""
    parent_ids = values.get("parent_ids")
    if not parent_ids:
        return "-"
    return ", ".join(str(parent_id) for parent_id in parent_ids)


def fmt_parent_cov(values):
    """parent_cov column: aggregate 'covered/total' across every parent.

    covered/total are summed rather than shown per-parent so this column
    stays a plain scalar (no format change for single-parent regions, which
    are the overwhelming majority). Truncation detection is unaffected: since
    covered <= total for every individual parent, the aggregate sum is < the
    aggregate total exactly when at least one parent lost records.
    """
    cov = values["cov_per_parent"]
    if not cov:
        return "-"
    covered = sum(c for c, _ in cov.values())
    total = sum(t for _, t in cov.values())
    return "{}/{}".format(covered, total)


def pair_entries(entries):
    """Pair each start hook with its matching exit hook.

    Returns (visits, dangling). Each visit is one entry/exit pair of an
    instrumented region: uid identifies the visit and parent_uid the enclosing
    visit, so a region entered many times per parent visit stays distinguishable
    from one entered once. dangling holds ids whose start hook was recorded but
    whose exit hook was not, meaning the capture was cut mid-visit.
    """
    stack = []
    visits = []
    uid = 0

    for entry in entries:
        entry_id, cyc = entry["id"], entry["cyc"]

        # A repeat of the id on top of the stack closes that visit.
        if stack and stack[-1]["id"] == entry_id:
            visit = stack.pop()
            visit["end"] = cyc
            visit["pcycles"] = cyc - visit["start"]
            visits.append(visit)
            continue

        open_ids = [visit["id"] for visit in stack]
        if entry_id in open_ids:
            raise ValueError(
                f"==> Interleaved loop detected! Loop {entry_id} is starting again before closing previous instance. "
                f"Currently open loops: {open_ids}"
            )

        uid += 1
        stack.append(
            {
                "uid": uid,
                "id": entry_id,
                "start": cyc,
                "parent_uid": stack[-1]["uid"] if stack else None,
                "parent_id": stack[-1]["id"] if stack else None,
                "path": stack[-1]["path"] + (entry_id,) if stack else (entry_id,),
            }
        )

    return visits, [visit["id"] for visit in stack]


def infer_record_cap(hooks, truncated_ids):
    """Infer lwp_handler's per-ID hook cap for legacy captures.

    lwp_handler stops recording an id once it has written lwp_max_records hooks
    for it (prof_utils.cc), and the JSON does not state that limit. Several ids
    stopping at the same hook count hints at the cap, but sibling regions
    entered equally often look exactly the same, so the count alone proves
    nothing. It is believed only once an id that demonstrably lost visits -- one
    missing from some of its parent's visits -- stopped at that same count.
    Returns None otherwise.

    A ceiling below MIN_PLAUSIBLE_CAP_HOOKS is rejected outright: a real cap
    is thousands of hooks, so a small ceiling is coincidence, not a limit.
    """
    if not hooks:
        return None

    ceiling = max(hooks.values())
    if ceiling < MIN_PLAUSIBLE_CAP_HOOKS:
        return None
    if sum(1 for count in hooks.values() if count == ceiling) < 2:
        return None
    if all(hooks[entry_id] != ceiling for entry_id in truncated_ids):
        return None
    return ceiling


def analyze(entries, lwp_metadata=None):
    """Build per-ID timings together with the coverage they were measured over.

    A capped id keeps only its earliest visits, so it spans less wall time than
    a parent entered fewer times. Subtracting the two then charges the missing
    visits to the parent as unaccounted cycles. Every id therefore also carries
    how much of its parent it covers, plus timings rescoped to the parent visits
    whose children are complete -- the only scope where child percentages and
    self time mean anything.

    A region reached from more than one call site keeps ALL of its parents
    (parent_ids), not a single voted winner: the vote used to pick the most
    frequent caller regardless of cost, silently discarding the others.

    Recorder metadata is authoritative when present. A clean cutoff at the
    per-ID cap leaves perfectly paired hooks, so structural coverage alone
    cannot reveal the lost hooks. An ID whose every hook was dropped exists
    only in recorder metadata, but still receives an unscaled summary row.
    """
    visits, dangling = pair_entries(entries)

    by_id = defaultdict(list)
    for visit in visits:
        by_id[visit["id"]].append(visit)
    for id_visits in by_id.values():
        id_visits.sort(key=lambda visit: visit["start"])

    children_of = defaultdict(list)
    for visit in visits:
        if visit["parent_uid"] is not None:
            children_of[visit["parent_uid"]].append(visit)

    # A visit costs two hooks; a dangling start costs one.
    hooks = Counter()
    for visit in visits:
        hooks[visit["id"]] += 2
    for entry_id in dangling:
        hooks[entry_id] += 1

    if lwp_metadata is None:
        max_records_per_id = None
        attempted_hooks = {}
        dropped_per_id_hooks = {}
        buffer_dropped_hooks = None
        capture_complete = None
    else:
        max_records_per_id = lwp_metadata["max_records_per_id"]
        attempted_hooks = {
            int(entry_id): count
            for entry_id, count in lwp_metadata["attempted_hooks"].items()
        }
        dropped_per_id_hooks = {
            int(entry_id): count
            for entry_id, count in lwp_metadata["dropped_per_id_hooks"].items()
        }
        buffer_dropped_hooks = lwp_metadata["dropped_global_hooks"]
        capture_complete = lwp_metadata["capture_complete"]

    summary = {}
    summary_ids = list(by_id)
    summary_ids.extend(
        entry_id for entry_id in attempted_hooks if entry_id not in by_id
    )
    for entry_id in summary_ids:
        id_visits = by_id[entry_id]
        parents = sorted(
            {v["parent_id"] for v in id_visits if v["parent_id"] is not None}
        )

        # Coverage per parent, so covered and total always describe the same
        # population. A single scalar parent_id is kept when there is only
        # one parent, so existing consumers see no change in the common case.
        cov_per_parent = {}
        for p in parents:
            p_visits = by_id.get(p, [])
            if p_visits:
                covered = len(
                    {v["parent_uid"] for v in id_visits if v["parent_id"] == p}
                )
                cov_per_parent[p] = (covered, len(p_visits))

        attempted = attempted_hooks.get(entry_id)
        if attempted is not None and attempted < hooks[entry_id]:
            raise ValueError(
                "LWP metadata reports fewer attempts than saved hooks for "
                f"ID {entry_id}"
            )
        dropped = attempted - hooks[entry_id] if attempted is not None else None
        dropped_at_cap = (
            dropped_per_id_hooks.get(entry_id, 0) if lwp_metadata is not None else None
        )
        dropped_at_buffer = dropped - dropped_at_cap if dropped is not None else None
        if dropped_at_buffer is not None and dropped_at_buffer < 0:
            raise ValueError(
                "LWP metadata reports more per-ID drops than total drops for "
                f"ID {entry_id}"
            )

        summary[entry_id] = {
            "pcycles": sum(visit["pcycles"] for visit in id_visits),
            "iter_count": len(id_visits),
            "parent_id": parents[0] if len(parents) == 1 else None,
            "parent_ids": parents,
            "cov_per_parent": cov_per_parent,
            "hooks": hooks[entry_id],
            "attempted_hooks": attempted,
            "dropped_hooks": dropped,
            "dropped_per_id_hooks": dropped_at_cap,
            "dropped_buffer_hooks": dropped_at_buffer,
            "recorder_truncated": dropped is not None and dropped > 0,
            "buffer_dropped_hooks": buffer_dropped_hooks,
            "capture_complete": capture_complete,
            # Missing from some parent's visits: the cap cut this id short.
            "truncated": any(c < t for c, t in cov_per_parent.values()),
            "dangling": entry_id in set(dangling),
        }

    if max_records_per_id is not None:
        cap = max_records_per_id
        for entry_id in summary:
            summary[entry_id]["at_cap"] = dropped_per_id_hooks.get(entry_id, 0) > 0
    else:
        # Needs the structural truncation above as corroboration, so it cannot
        # be folded into the loop that fills it in.
        cap = infer_record_cap(hooks, [i for i in summary if summary[i]["truncated"]])
        for entry_id in summary:
            summary[entry_id]["at_cap"] = cap is not None and hooks[entry_id] >= cap

    for entry_id in summary:
        id_visits = by_id[entry_id]
        if summary[entry_id]["at_cap"] and id_visits:
            last_visit = max(id_visits, key=lambda visit: visit["start"])
            summary[entry_id]["cap_parent_path"] = last_visit["path"][:-1]
        else:
            summary[entry_id]["cap_parent_path"] = None

    for entry_id in summary:
        id_visits = by_id[entry_id]
        _scope_to_complete_visits(summary, entry_id, id_visits, children_of)

    unscaled = attribute_exclusive(summary)

    return summary, cap, dangling, unscaled


def _scope_to_complete_visits(summary, entry_id, id_visits, children_of):
    """Restrict an id's timings to the visits where its children are complete.

    A parent visit is usable only if every child id shows up in it. A dangling
    child start identifies a visit cut mid-way; merely reaching the recorder's
    per-ID cap does not, because the last saved visit may be fully paired.

    A child's completeness is judged PER PARENT: a child truncated under one
    parent still has valid, complete data under a different parent, and that
    parent's visits must not be discarded on the strength of a sibling's loss.
    """
    visits_by_path = defaultdict(list)
    for visit in id_visits:
        visits_by_path[visit["path"]].append(visit)

    scoped_contexts = {}
    all_child_ids = set()
    child_pcycles = Counter()
    child_counts = Counter()
    scoped = 0
    scoped_self = 0
    scoped_instances = 0
    best = 0.0

    for path, path_visits in visits_by_path.items():
        present = [
            {child["id"] for child in children_of[visit["uid"]]}
            for visit in path_visits
        ]
        context_child_ids = sorted(set().union(*present)) if present else []
        all_child_ids.update(context_child_ids)

        partial = set()
        for child_id in context_child_ids:
            child = summary[child_id]
            covered = sum(child_id in ids for ids in present)
            truncated_here = covered < len(path_visits)
            at_cap_here = child["at_cap"] and child["cap_parent_path"] == path
            if truncated_here or at_cap_here:
                partial.add(max(i for i, ids in enumerate(present) if child_id in ids))

        if context_child_ids:
            scope = [
                visit
                for i, visit in enumerate(path_visits)
                if set(context_child_ids) <= present[i] and i not in partial
            ]
        else:
            scope = list(path_visits)

        context_child_pcycles = Counter()
        context_child_counts = Counter()
        for visit in scope:
            for child in children_of[visit["uid"]]:
                context_child_pcycles[child["id"]] += child["pcycles"]
                context_child_counts[child["id"]] += 1

        context_scoped = sum(visit["pcycles"] for visit in scope)
        context_self = context_scoped - sum(context_child_pcycles.values())
        scoped_contexts[path] = {
            "pcycles": sum(visit["pcycles"] for visit in path_visits),
            "iter_count": len(path_visits),
            "scoped_instances": len(scope),
            "scoped_pcycles": context_scoped,
            "scoped_self": context_self,
            "scoped_children": context_child_pcycles,
            "scoped_child_counts": context_child_counts,
        }

        child_pcycles.update(context_child_pcycles)
        child_counts.update(context_child_counts)
        scoped += context_scoped
        scoped_self += context_self
        scoped_instances += len(scope)

        for visit in path_visits:
            covered = sum(child["pcycles"] for child in children_of[visit["uid"]])
            if visit["pcycles"]:
                best = max(best, covered / visit["pcycles"])

    summary[entry_id].update(
        {
            "child_ids": sorted(all_child_ids),
            "total_instances": len(id_visits),
            "scoped_instances": scoped_instances,
            "scoped_pcycles": scoped,
            "scoped_self": scoped_self,
            "scoped_children": child_pcycles,
            "scoped_child_counts": child_counts,
            "scoped_contexts": scoped_contexts,
            "best_visit_coverage": best,
        }
    )


def attribute_exclusive(summary):
    """Charge every id its own cycles only, on a whole-capture scale.

    pcycles is inclusive, and for a truncated id it also spans less wall time
    than its parent, so neither number ranks regions against each other. Both
    are fixed by one multiplier per region: everything measured inside a
    parent's usable visits is short of that parent's true total by the same
    factor, so scale(P) = full inclusive of P / P's in-scope inclusive carries
    any child or self figure measured there onto the full capture.

    A region reached from several parents ACCUMULATES a contribution from
    each of them (+=), rather than the last parent processed overwriting the
    others. Processing is topological over the parent/child graph rather than
    a plain BFS, so a cycle in that graph (regions mutually nested) cannot
    spin the walk forever, and a region that is never reached from any root
    is reported as unscaled (None) rather than a false zero.

    Returns the ids left unscaled: those whose own visit had no usable scope,
    or that a cycle/missing root prevented from ever being reached.
    """
    roots = [i for i in summary if not summary[i]["parent_ids"]]
    for entry_id in summary:
        summary[entry_id]["inclusive"] = 0.0
        summary[entry_id]["exclusive"] = None
        summary[entry_id]["calls"] = 0.0
        summary[entry_id]["partially_unscaled"] = False
        for context in summary[entry_id]["scoped_contexts"].values():
            context["inclusive"] = 0.0
            context["exclusive"] = None
            context["calls"] = 0.0
            context["seeded"] = False

    indeg = {i: 0 for i in summary}
    succ = defaultdict(list)
    for i in summary:
        for c in summary[i]["scoped_children"]:
            if c in summary:
                succ[i].append(c)
                indeg[c] += 1

    for entry_id in roots:
        # Nothing encloses a root, so its recorded total is its whole extent.
        for context in summary[entry_id]["scoped_contexts"].values():
            context["inclusive"] = float(context["pcycles"])
            context["calls"] = float(context["iter_count"])
            context["seeded"] = True

    queue = [i for i in summary if indeg[i] == 0]
    processed = set()

    while queue:
        entry_id = queue.pop(0)
        processed.add(entry_id)
        values = summary[entry_id]

        contexts = values["scoped_contexts"].values()
        for path, context in values["scoped_contexts"].items():
            if not context["seeded"] or not context["scoped_pcycles"]:
                continue

            scale = context["inclusive"] / context["scoped_pcycles"]
            context["exclusive"] = context["scoped_self"] * scale
            call_scale = context["calls"] / context["scoped_instances"]

            for child_id, child_pcycles in context["scoped_children"].items():
                if child_id not in summary:
                    continue

                child_path = path + (child_id,)
                child_context = summary[child_id]["scoped_contexts"].get(child_path)
                if child_context is None:
                    continue

                child_context["inclusive"] += child_pcycles * scale
                child_context["calls"] += (
                    context["scoped_child_counts"][child_id] * call_scale
                )
                child_context["seeded"] = True

        scaled_contexts = [
            context
            for context in contexts
            if context["seeded"] and context["exclusive"] is not None
        ]
        values["partially_unscaled"] = bool(scaled_contexts) and len(
            scaled_contexts
        ) < len(values["scoped_contexts"])
        if scaled_contexts:
            values["inclusive"] = sum(
                context["inclusive"] for context in scaled_contexts
            )
            values["exclusive"] = sum(
                context["exclusive"] for context in scaled_contexts
            )
            values["calls"] = sum(context["calls"] for context in scaled_contexts)
        else:
            values["inclusive"] = values["exclusive"] = values["calls"] = None

        for child_id in succ[entry_id]:
            indeg[child_id] -= 1
            if indeg[child_id] == 0:
                queue.append(child_id)

    return [i for i in summary if i not in processed or summary[i]["exclusive"] is None]


def rank_exclusive(summary):
    """Order regions by exclusive cost, most expensive first.

    Ties are broken by id so output is deterministic run to run -- otherwise
    two regions with equal exclusive cost can swap places between runs with
    no underlying change, which shows up as spurious diffs.
    """
    ranked = [
        (values["exclusive"], entry_id)
        for entry_id, values in summary.items()
        if values["exclusive"] is not None and not values["partially_unscaled"]
    ]
    ranked.sort(key=lambda t: (-t[0], t[1]))
    return [entry_id for _, entry_id in ranked]


def load_capture(json_filename):
    """Load saved hooks and optional recorder metadata from an LWP capture."""
    with open(json_filename, "r") as f:
        data = json.load(f)

    metadata = data.get("metadata", {}).get("lwp")
    return data["entries"], metadata


def get_record_format(metadata):
    record_format = (metadata or {}).get("record_format", "timestamps")
    if record_format not in ("timestamps", "aggregate_cycles_v1"):
        raise ValueError(f"Unsupported LWP record format: {record_format!r}")
    return record_format


def validate_aggregate_metadata(metadata, entry_count):
    capture_complete = metadata.get("capture_complete")
    if type(capture_complete) is not bool:
        raise ValueError("Aggregate LWP metadata requires boolean capture_complete")
    if "saved_regions" in metadata:
        saved_regions = metadata["saved_regions"]
        if type(saved_regions) is not int or saved_regions != entry_count:
            raise ValueError(
                "Aggregate LWP metadata does not match the number of regions"
            )
    active_regions = metadata.get("active_regions", 0)
    if type(active_regions) is not int or active_regions < 0:
        raise ValueError("Aggregate LWP active_regions must be a nonnegative integer")
    recorder_error = metadata.get("recorder_error", False)
    if type(recorder_error) is not bool:
        raise ValueError("Aggregate LWP recorder_error must be boolean")
    if capture_complete and (active_regions or recorder_error):
        raise ValueError("Aggregate LWP capture_complete disagrees with recorder state")
    return capture_complete


def analyze_aggregate(entries, metadata):
    capture_complete = validate_aggregate_metadata(metadata, len(entries))
    summary = {}
    for entry in entries:
        entry_id = entry.get("id")
        total = entry.get("total_cyc")
        count = entry.get("count")
        if type(entry_id) is not int or entry_id < 0:
            raise ValueError("Aggregate LWP region ID must be a nonnegative integer")
        if entry_id in summary:
            raise ValueError(f"Duplicate aggregate LWP region ID: {entry_id}")
        if type(total) is not int or not 0 <= total < 1 << 64:
            raise ValueError(f"Invalid aggregate LWP total_cyc for ID {entry_id}")
        if type(count) is not int or not 0 < count < 1 << 64:
            raise ValueError(f"Invalid aggregate LWP count for ID {entry_id}")
        parent_ids = None
        if "parent_ids" in entry:
            raw_parent_ids = entry["parent_ids"]
            if not isinstance(raw_parent_ids, list) or any(
                type(parent_id) is not int or parent_id < 0
                for parent_id in raw_parent_ids
            ):
                raise ValueError(f"Invalid aggregate LWP parent_ids for ID {entry_id}")
            parent_ids = sorted(set(raw_parent_ids))
        summary[entry_id] = {
            "record_format": "aggregate_cycles_v1",
            "pcycles": total,
            "iter_count": count,
            "avg_pcycles": total / count,
            "inclusive": total,
            "exclusive": None,
            "calls": count,
            "capture_complete": capture_complete,
            "parent_ids": parent_ids,
        }
    return summary, None, [], []


def analyze_capture(entries, metadata):
    if get_record_format(metadata) == "aggregate_cycles_v1":
        return analyze_aggregate(entries, metadata)
    return analyze(entries, metadata)


def process_json(json_filename):
    entries, metadata = load_capture(json_filename)
    return analyze_capture(entries, metadata)


def process_dump_file(dump_file):
    # Parse location file
    id_to_location = defaultdict(list)
    id_to_ops = defaultdict(list)

    with open(dump_file, "r") as loc_file:
        for line in loc_file:
            line = line.strip()
            # Split the line into location and ops parts
            if " | Collected ops:" in line:
                loc_part, ops_part = line.split(" | Collected ops:", 1)

                # Parse location and ID
                loc_match = re.search(
                    r"Location ([\d,\s]+) corresponds to ID (\d+)", loc_part
                )
                if loc_match:
                    locations_str = loc_match.group(1)
                    loop_id = int(loc_match.group(2))
                    locations = [int(loc.strip()) for loc in locations_str.split(",")]
                    id_to_location[loop_id] = locations

                    # Parse ops (can be empty)
                    ops = [op.strip() for op in ops_part.split(",") if op.strip()]
                    id_to_ops[loop_id] = ops
    return id_to_location, id_to_ops


# Write results to CSV
def write_to_csv(
    summary, id_to_location, id_to_ops, path="/tmp/lwp_output.csv", record_format=None
):
    if record_format is None and summary:
        record_format = next(iter(summary.values())).get("record_format")
    if get_record_format({"record_format": record_format or "timestamps"}) == (
        "aggregate_cycles_v1"
    ):
        write_aggregate_to_csv(summary, id_to_location, id_to_ops, path)
        return
    with open(path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "ID",
                "pcycles",
                "iter_count",
                "parent-id",
                "line_num",
                "ops",
                "hooks",
                "at_cap",
                "parent_cov",
                "truncated",
                "scoped_instances",
                "scoped_pcycles",
                "scoped_self_pcycles",
                "scoped_children_pct",
                "inclusive_pcycles",
                "exclusive_pcycles",
                "attempted_hooks",
                "dropped_hooks",
                "recorder_truncated",
                "buffer_dropped_hooks",
                "capture_complete",
            ]
        )
        for loop_id in sorted(summary):
            values = summary[loop_id]
            parent_id = fmt_parents(values)
            location = id_to_location.get(loop_id, [])
            ops = id_to_ops.get(loop_id, [])
            parent_cov = fmt_parent_cov(values)
            scoped = values["scoped_pcycles"]
            children_pct = (
                "{:.2f}".format(100 * sum(values["scoped_children"].values()) / scoped)
                if scoped and values["child_ids"]
                else "-"
            )
            writer.writerow(
                [
                    loop_id,
                    values["pcycles"],
                    values["iter_count"],
                    parent_id,
                    location,
                    ops,
                    values["hooks"],
                    "yes" if values["at_cap"] else "no",
                    parent_cov,
                    "yes" if values["truncated"] else "no",
                    values["scoped_instances"],
                    scoped,
                    values["scoped_self"],
                    children_pct,
                    "-" if values["inclusive"] is None else round(values["inclusive"]),
                    "-" if values["exclusive"] is None else round(values["exclusive"]),
                    (
                        "-"
                        if values["attempted_hooks"] is None
                        else values["attempted_hooks"]
                    ),
                    (
                        "-"
                        if values["dropped_hooks"] is None
                        else values["dropped_hooks"]
                    ),
                    "yes" if values["recorder_truncated"] else "no",
                    (
                        "-"
                        if values["buffer_dropped_hooks"] is None
                        else values["buffer_dropped_hooks"]
                    ),
                    (
                        "-"
                        if values["capture_complete"] is None
                        else "yes" if values["capture_complete"] else "no"
                    ),
                ]
            )

    print(f"==> LWP data is processed and CSV file '{path}' has been created.")


def write_aggregate_to_csv(summary, id_to_location, id_to_ops, path):
    with open(path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "ID",
                "pcycles",
                "iter_count",
                "parent-id",
                "avg_pcycles",
                "line_num",
                "ops",
                "inclusive_pcycles",
                "exclusive_pcycles",
                "capture_complete",
            ]
        )
        for entry_id in sorted(summary):
            values = summary[entry_id]
            writer.writerow(
                [
                    entry_id,
                    values["pcycles"],
                    values["iter_count"],
                    fmt_parents(values),
                    values["avg_pcycles"],
                    id_to_location.get(entry_id, []),
                    id_to_ops.get(entry_id, []),
                    values["inclusive"],
                    "-",
                    "yes" if values["capture_complete"] else "no",
                ]
            )
    print(
        f"==> Aggregate LWP data is processed and CSV file '{path}' has been created."
    )


def report_aggregate(summary, id_to_location, id_to_ops):
    print("\n==> Aggregate inclusive timings (all caller contexts combined)")
    print(
        "    Inclusive totals can overlap; do not sum them as whole-capture time. "
        "Per-parent timings and exclusive timings are unavailable."
    )
    print(
        "\n    {:>4}  {:>16}  {:>12}  {:>14}  {}".format(
            "ID", "Inclusive cycles", "Calls", "Average cycles", "Operation"
        )
    )
    for entry_id in sorted(
        summary, key=lambda region: (-summary[region]["pcycles"], region)
    ):
        values = summary[entry_id]
        label = ", ".join(id_to_ops.get(entry_id, [])[:3]) or f"region {entry_id}"
        if id_to_location.get(entry_id):
            label += f"  [line {id_to_location[entry_id][0]}]"
        print(
            "    {:>4}  {:>16,}  {:>12,}  {:>14,.2f}  {}".format(
                entry_id,
                values["pcycles"],
                values["iter_count"],
                values["avg_pcycles"],
                label,
            )
        )


def report_bottlenecks(summary, unscaled, id_to_location, id_to_ops, threshold=90.0):
    """Rank regions by their own cycles, deepest attribution first.

    Exclusive cost partitions the capture, so these shares add up and the list
    can be cut once it explains `threshold` percent. A region holding children
    appears only with whatever time is left after them, which is what separates
    a real bottleneck from a parent that merely contains one.
    """
    roots = [i for i in summary if not summary[i]["parent_ids"]]
    total = sum(summary[i]["pcycles"] for i in roots)
    if not total:
        return

    ranked = rank_exclusive(summary)
    print("\n==> Bottlenecks by exclusive cost (own cycles, children removed)")
    print(
        "    Total {:,} cyc over {} invocation(s) of id {}.".format(
            total, summary[roots[0]]["iter_count"], roots[0]
        )
    )
    if unscaled:
        print(
            "    WARNING: ids {} are omitted: no visit of them or of their "
            "parent has complete children, so their own cycles cannot be "
            "separated from their children's.".format(sorted(set(unscaled)))
        )

    print(
        "\n    {:>4}  {:>16} {:>7} {:>7}  {:>9}  {}".format(
            "ID", "Exclusive", "Share", "Cumul", "Calls", "Operation"
        )
    )
    cumulative = 0.0
    for entry_id in ranked:
        values = summary[entry_id]
        share = 100 * values["exclusive"] / total
        cumulative += share
        label = ", ".join(id_to_ops.get(entry_id, [])[:3])
        if not label:
            label = "region {} self".format(entry_id)
        if id_to_location.get(entry_id):
            label += "  [line {}]".format(id_to_location[entry_id][0])
        print(
            "    {:>4}  {:>16,} {:>6.2f}% {:>6.2f}%  {:>9,} {}".format(
                entry_id,
                round(values["exclusive"]),
                share,
                cumulative,
                round(values["calls"]),
                label,
            )
        )
        # Keep going past the threshold only while rows are still individually
        # worth naming.
        if cumulative >= threshold and share < 1.0:
            break

    print("\n    Listed rows account for {:.2f}% of the capture.".format(cumulative))


def report_recorder_status(metadata, entry_count):
    """Report what the recorder knows about lost hooks."""
    if metadata is None:
        print(
            "    Recorder metadata unavailable; capture completeness "
            "cannot be verified."
        )
        return False

    if get_record_format(metadata) == "aggregate_cycles_v1":
        complete = validate_aggregate_metadata(metadata, entry_count)
        if complete:
            print("    Recorder reports a complete aggregate capture.")
        else:
            print(
                "    WARNING: aggregate LWP capture is incomplete. "
                "Inclusive totals, counts, and averages cover only recorded completions."
            )
        return not complete

    global_drops = metadata["dropped_global_hooks"]
    per_id_drops = metadata["dropped_per_id_hooks"]
    per_id_total = sum(per_id_drops.values())

    # Reject inconsistent metadata rather than trusting a false "complete".
    if metadata["saved_hooks"] != entry_count:
        raise ValueError("LWP metadata does not match the number of entries")

    attempts = sum(metadata["attempted_hooks"].values())
    if attempts != entry_count + global_drops + per_id_total:
        raise ValueError("LWP attempted and dropped hook counts disagree")

    incomplete = global_drops > 0 or per_id_total > 0
    if metadata["capture_complete"] != (not incomplete):
        raise ValueError("LWP capture_complete disagrees with drop counts")

    if global_drops:
        print("    WARNING: shared LWP buffer filled; capture is incomplete.")
        print(f"    Shared buffer rejected {global_drops} hook(s).")

    if per_id_total:
        details = ", ".join(
            f"ID {entry_id}: {count}"
            for entry_id, count in sorted(
                per_id_drops.items(), key=lambda item: int(item[0])
            )
        )
        print(
            "    WARNING: per-ID LWP limit reached; "
            f"capture is incomplete. Dropped hooks: {details}."
        )

    if incomplete:
        print(
            "    Recorded call counts and cycles cover only saved events; "
            "derived estimates and rankings may be unreliable."
        )
    else:
        print("    Recorder reports no dropped hooks.")

    return incomplete


def report_coverage(summary, cap, dangling, id_to_location, metadata=None):
    """Warn about ids the collector cut short, before any timing is trusted."""
    print("\n==> Coverage check")

    capped = sorted(i for i in summary if summary[i]["at_cap"])
    per_id_cut = sorted(i for i in summary if summary[i]["dropped_per_id_hooks"])

    if metadata is not None and per_id_cut:
        details = ", ".join(
            f"ID {entry_id}: {summary[entry_id]['dropped_per_id_hooks']}"
            for entry_id in per_id_cut
        )
        print(
            f"    Recorder per-ID hook cap: {cap}. "
            f"Dropped hooks: {details}. Raise lwp_max_records in "
            "prof_utils.cc to lift it."
        )
    elif metadata is not None:
        print(f"    Recorder per-ID hook cap: {cap}; no ID exceeded it.")
    elif cap is None:
        print("    No per-ID cap was inferred from saved entries.")
    else:
        print(
            f"    Suspected per-ID hook cap: {cap} ({len(capped)} of {len(summary)} "
            f"ids stop there). Raise lwp_max_records in prof_utils.cc to lift it."
        )

    missing = sorted(i for i in summary if i not in id_to_location)
    if missing:
        print(
            f"    WARNING: the infodump maps {len(summary) - len(missing)} of "
            f"{len(summary)} ids. It is rewritten from ID 1 by every compiler "
            f"process, so a later compile likely clobbered it -- re-capture it "
            f"alongside the matching run."
        )

    if dangling:
        print(
            f"    WARNING: {len(dangling)} start hook(s) never closed (ids "
            f"{sorted(set(dangling))}); the capture was cut mid-visit."
        )

    for entry_id, values in sorted(summary.items()):
        if not values["partially_unscaled"]:
            continue
        unscaled_paths = sorted(
            path
            for path, context in values["scoped_contexts"].items()
            if not context["seeded"] or context["exclusive"] is None
        )
        paths = ", ".join(" -> ".join(map(str, path)) for path in unscaled_paths)
        print(
            f"    WARNING: ID {entry_id} has unscalable path(s): {paths}. "
            "Its reported values cover only scalable paths and it is excluded "
            "from bottleneck rankings."
        )

    cut = sorted(i for i in summary if summary[i]["truncated"])
    if not cut:
        print("    No id is missing from any of its parent's visits.")
        return

    print(
        f"    {len(cut)} id(s) cover only part of their parent. Their whole-file\n"
        f"    pcycles span less wall time than the parent's, so do not subtract\n"
        f"    the two -- use the scoped numbers below."
    )
    for loop_id in cut:
        values = summary[loop_id]
        for p, (covered, total) in sorted(values["cov_per_parent"].items()):
            if covered < total:
                print(
                    "      ID {:>3} under {:>3}: present in {}/{} parent visits".format(
                        loop_id, p, covered, total
                    )
                )


def report_hot_spots(summary, id_to_location, id_to_ops):
    """Break each parent down over the visits where its children are complete."""
    parents = [i for i in summary if summary[i]["child_ids"]]
    if not parents:
        return

    print("\n==> Hot spots (scoped to parent visits with complete child data)")
    for loop_id in sorted(parents, key=lambda i: -summary[i]["scoped_pcycles"]):
        values = summary[loop_id]
        label = "ID {}".format(loop_id)
        if values["parent_ids"]:
            label += " under {}".format(fmt_parents(values))
        if id_to_location.get(loop_id):
            label += " at line {}".format(id_to_location[loop_id])

        if not values["scoped_instances"]:
            print(
                "\n  {}: NO usable visit -- children exhausted their cap inside\n"
                "      the first one (best coverage {:.2f}%). Raise "
                "lwp_max_records.".format(label, 100 * values["best_visit_coverage"])
            )
            continue

        scoped = values["scoped_pcycles"]
        print(
            "\n  {}: {}/{} visits, {:,} cyc".format(
                label, values["scoped_instances"], values["total_instances"], scoped
            )
        )
        rows = sorted(values["scoped_children"].items(), key=lambda kv: -kv[1])
        for child_id, pcycles in rows:
            ops = id_to_ops.get(child_id, [])
            print(
                "      ID {:>3}  {:>18,}  {:>6.2f}%  n={:<5} {}".format(
                    child_id,
                    pcycles,
                    100 * pcycles / scoped if scoped else 0,
                    values["scoped_child_counts"][child_id],
                    ", ".join(ops[:3]),
                )
            )
        print(
            "      {:>6}  {:>18,}  {:>6.2f}%".format(
                "self",
                values["scoped_self"],
                100 * values["scoped_self"] / scoped if scoped else 0,
            )
        )


def process_mlirbc(mlir_file):
    # Construct the new filename by inserting '-new' before the extension
    base_name, ext = os.path.splitext(mlir_file)
    new_mlir_file = f"{base_name}-noconst{ext}"

    # Run the shell command to filter out lines starting with 'torch_tensor_'
    command = f'egrep -v "^ *torch_tensor_" "{mlir_file}" > "{new_mlir_file}"'
    subprocess.run(command, shell=True, check=True)

    print(f"==> Constants removed in initial linalg IR, saved as: {new_mlir_file}")


def process_lwp_data(json_filename, dump_file, initial_linalg_IR=None):
    if initial_linalg_IR:
        print(f"Using initial linalg file: {initial_linalg_IR}")
        process_mlirbc(initial_linalg_IR)
    else:
        print("No initial linalg file provided.")

    entries, metadata = load_capture(json_filename)
    record_format = get_record_format(metadata)

    # Warn before parsing: dropped hooks can leave an unpairable event stream.
    print("\n==> Recorder status")
    incomplete = report_recorder_status(metadata, len(entries))

    summary, cap, dangling, unscaled = analyze_capture(entries, metadata)

    id_to_location, id_to_ops = process_dump_file(dump_file)

    if record_format == "aggregate_cycles_v1":
        write_to_csv(summary, id_to_location, id_to_ops, record_format=record_format)
        report_aggregate(summary, id_to_location, id_to_ops)
        return

    report_coverage(summary, cap, dangling, id_to_location, metadata)
    write_to_csv(summary, id_to_location, id_to_ops)

    if incomplete or dangling:
        print(
            "==> Skipping bottleneck and hot-spot rankings because "
            "the capture is incomplete."
        )
    else:
        report_bottlenecks(summary, unscaled, id_to_location, id_to_ops)
        report_hot_spots(summary, id_to_location, id_to_ops)


if __name__ == "__main__":
    if len(sys.argv) == 3 or len(sys.argv) == 4:
        input_file = sys.argv[1]
        dump_file = sys.argv[2]
        initial_linalg_file = sys.argv[3] if len(sys.argv) == 4 else None
        process_lwp_data(input_file, dump_file, initial_linalg_file)
    else:
        print(
            "==> Invalid number of arguments. Usage: python process_lwp.py <input_file.json> <dump_file.txt> [<initial_linalg.mlir>]"
        )
        print(
            "==> For hexagon-mlir pipeline with lwp enabled, <input_file.json> can be found in /tmp/lwp.json and <dump_file.txt> can be found in /tmp/lwp_infodump.txt."
        )
        print(
            "==> Passing <initial_linalg.mlir> is optional and not valid for triton workflow. It can also be found in /tmp/initial-linalg.mlir, if applicable"
        )
