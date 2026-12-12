"""Freeze paired cohorts, run live conditions and summarize version comparisons.

Invoke this file directly when selecting a different package checkout with
--code-root. All live traces remain under --out, outside the source tree.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from filecmp import cmp
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean
import sys
from tempfile import NamedTemporaryFile


DATASETS = ("dv500", "rgbth", "rgbt_ground")
CONDITIONS = ("static_rgb", "static_ir", "static_dual", "vanilla_vista", "thermoharness_v4", "thermoharness_v8",
              "thermoharness_v9", "thermoharness_v9_rgb", "thermoharness_v9_raw")
# Historical imports only read archived JSONL files.
HISTORICAL_CONDITIONS = {
    "static": ("qwen3_full_v2", "static_dual"),
    "vanilla": ("qwen3_full_v2", "vanilla_vista"),
    "v3": ("qwen3_full_v3_20261211", "thermovista_stage1"),
}
DEFAULT_CODE = Path(__file__).resolve().parents[2]
RGBTH_PAIR_FOLD_SEED = 2026121206


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def pin(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    if json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Froze a different configuration in {path}")


def ground_selection(rows, count, seed, split, excluded):
    groups = defaultdict(list)
    for row in rows:
        if row.group_id not in excluded:
            groups[row.group_id].append(row)
    by_source = defaultdict(list)
    for group_id, questions in groups.items():
        by_source[questions[0].source].append(group_id)
    if not 0 < count <= len(groups):
        raise ValueError(f"Ground {split} has {len(groups)} eligible images, requested {count}")
    allocation = {source: count * len(items) // len(groups) for source, items in by_source.items()}
    order = sorted(by_source, key=lambda s: (-(count * len(by_source[s]) % len(groups)), s))
    for source in order[:count - sum(allocation.values())]:
        allocation[source] += 1
    selected = set()
    for source, candidates in by_source.items():
        ranked = sorted(candidates, key=lambda g: digest([seed, split, "image", g]))
        for group_id in ranked[:allocation[source]]:
            question = min(groups[group_id], key=lambda r: digest([seed, split, "question", r.sample_id]))
            selected.add(question.sample_id)
    return [row for row in rows if row.sample_id in selected]


def describe_datasets(data):
    return {
        name: dict(sample_ids=[row.sample_id for row in rows], n=len(rows),
                   groups=len({row.group_id for row in rows}), sources=dict(Counter(row.source for row in rows)),
                   sha256=digest([row.model_dump() for row in rows]))
        for name, rows in data.items()
    }


def prepare_rgbth_pair_fold(args, manifest_file, rows):
    if args.split != "test" or args.exclude_test_manifest is not None:
        raise ValueError("RGB-Th paired folds require --split test without Ground exclusions")
    paired = [row for row in rows if row.modality_scope == "rgb_ir"]
    scenes = sorted({row.group_id for row in paired}, key=lambda group: digest([RGBTH_PAIR_FOLD_SEED, group]))
    if len(paired) != 812 or len(scenes) != 29:
        raise ValueError("Expected the official RGB-Th paired set of 812 questions across 29 scenes")
    development, confirmation = scenes[:9], scenes[9:]
    fold = args.rgbth_pair_fold
    chosen = set(development if fold == "development" else confirmation)
    data = {"rgbth": [row for row in paired if row.group_id in chosen]}
    pin(manifest_file, dict(
        split=args.split,
        rgbth_pair_fold=dict(
            name=fold,
            seed=RGBTH_PAIR_FOLD_SEED,
            rule="Rank whole scene IDs with SHA-256. Assign the first 9 to development and the remaining 20 to confirmation.",
            development_scenes=development,
            confirmation_scenes=confirmation,
            prior_exposure="V3 and V4 aggregate reports previously covered all 29 scenes. "
                           "The V6 confirmation fold uses the existing RGB-Th test scenes.",
        ),
        datasets=describe_datasets(data),
    ))
    print(f"Froze RGB-Th {fold}: {len(data['rgbth'])} paired questions across {len(chosen)} scenes")
    return data


def cohort(args, out=None):
    from thermoharness.datasets import load_dv500, load_rgbt_ground, load_rgbth_bench

    manifest_file = (out or args.out) / args.split / "cohort.json"
    loaders = {"rgbt_ground": lambda: load_rgbt_ground(split=args.split)}
    if args.split == "test":
        loaders.update(dv500=load_dv500, rgbth=load_rgbth_bench)
    if args.action != "prepare":
        manifest = json.loads(manifest_file.read_text())
        if manifest["split"] != args.split:
            raise ValueError(f"Frozen cohort split differs from requested {args.split}: {manifest_file}")
        rows_by_dataset = {}
        for name, entry in manifest["datasets"].items():
            if name not in loaders:
                raise ValueError(f"Unsupported dataset in frozen {args.split} cohort: {name}")
            lookup = {row.sample_id: row for row in loaders[name]()}
            rows_by_dataset[name] = [lookup[sample_id] for sample_id in entry["sample_ids"]]
            if digest([row.model_dump() for row in rows_by_dataset[name]]) != entry["sha256"]:
                raise ValueError(f"Dataset content differs from frozen cohort: {name}")
        return rows_by_dataset

    if args.rgbth_pair_fold:
        return prepare_rgbth_pair_fold(args, manifest_file, load_rgbth_bench(subset="pair"))
    rows_by_dataset = {name: loader() for name, loader in loaders.items()}
    ground = rows_by_dataset["rgbt_ground"]
    excluded = set()
    if args.split == "test" and args.exclude_test_manifest is not None:
        test_manifest = json.loads(args.exclude_test_manifest.read_text())
        lookup = {sample.sample_id: sample.group_id for sample in ground}
        excluded = {lookup[sample_id] for sample_id in test_manifest["ordered_sample_ids"]}
    other_split = "val" if args.split == "test" else "test"
    other_groups = {row.group_id for row in load_rgbt_ground(split=other_split)}
    overlap = {row.group_id for row in ground} & other_groups
    if args.ground_full:
        if args.split != "test" or args.exclude_test_manifest is not None:
            raise ValueError("Full Ground requires the official test split with no pilot exclusions")
        ground_sampling = "All official test expressions in source order"
    else:
        rows_by_dataset["rgbt_ground"] = ground_selection(
            ground, args.ground_count, args.seed, args.split, excluded | overlap,
        )
        ground_sampling = "SHA-256 ranks images by source, then selects one question per image"
    manifest = {
        "split": args.split,
        "seed": args.seed,
        "ground_sampling": ground_sampling,
        "ground_cross_split_overlap_excluded": 0 if args.ground_full else len(overlap),
        "ground_previous_pilot_groups_excluded": len(excluded),
        "datasets": describe_datasets(rows_by_dataset),
    }
    pin(manifest_file, manifest)
    print(f"Froze {args.split}: " + ", ".join(f"{name}={len(rows)}" for name, rows in rows_by_dataset.items()))
    return rows_by_dataset


def arm_dir(args, label):
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", label) is None:
        raise ValueError(f"Invalid arm label: {label}")
    return args.out / args.split / label


def selected_datasets(args, data):
    names = args.datasets or list(data)
    if len(set(names)) != len(names) or not set(names) <= data.keys():
        raise ValueError("Requested datasets must be distinct members of the frozen split")
    return names


async def run_condition(args, data):
    from thermoharness import HarnessConfig, OpenAIAsyncVLMClient, ThermoHarness
    import yaml

    directory = arm_dir(args, args.label)
    config = yaml.safe_load(args.config.read_text()) or {}
    overrides = json.loads(args.config_overrides)
    if not isinstance(overrides, dict):
        raise ValueError("Overrides must be a JSON object")
    config.update(overrides, condition=args.condition, save_thumbnails=False)
    config = HarnessConfig.model_validate(config)
    datasets = selected_datasets(args, data)
    source = args.code_root / "thermoharness"
    source_files = {str(path.relative_to(source)): sha256(path.read_bytes()).hexdigest()
                    for path in sorted(source.glob("*.py"))}
    manifest = dict(mode="live", code_root=str(args.code_root), model=args.model,
                    endpoints=args.endpoints, concurrency=args.concurrency,
                    source_files=source_files, config=config.model_dump())
    # Preserve the manifest format of completed runs using the default timeout.
    if args.request_timeout != 120.0:
        manifest["request_timeout"] = args.request_timeout
    pin(directory / "run.json", manifest)

    async def run_shard(name, rows, index, endpoint):
        client = OpenAIAsyncVLMClient(args.model, endpoint, max_concurrency=args.concurrency,
                                     guided_json=args.guided_json, timeout=args.request_timeout)
        try:
            path = directory / name / f"shard{index:02d}.jsonl"
            harness = ThermoHarness(config, client)
            traces = await harness.run_batch(rows, path, concurrency=args.concurrency)
            print(f"{args.label} {name} shard {index}: {len(traces)} rows, {client.calls} new calls", flush=True)
        finally:
            await client.close()

    for name in datasets:
        await asyncio.gather(*(
            run_shard(name, data[name][index::len(args.endpoints)], index, endpoint)
            for index, endpoint in enumerate(args.endpoints)
        ))


def checked_rows(paths, samples, model=None, condition=None, allow_extra=False):
    lookup = {row.sample_id: row.model_dump() for row in samples}
    records = {}
    for path in sorted(paths):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["sample_id"]
                if key not in lookup and allow_extra:
                    continue
                if key not in lookup or key in records:
                    raise ValueError(f"Unexpected or duplicate row {key}: {path}")
                if any(row[field] != value for field, value in lookup[key].items()):
                    raise ValueError(f"Sample metadata differs for {key}: {path}")
                if row["palette"] != "white_hot" or (model and row["model"] != model):
                    raise ValueError(f"Palette or model differs for {key}: {path}")
                if condition and row["condition"] != condition:
                    raise ValueError(f"Condition differs for {key}: {path}")
                records[key] = row
    missing = set(lookup) - records.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} rows, including {min(missing)}")
    return [records[row.sample_id] for row in samples]


def pin_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    try:
        os.link(temporary, path)
    except FileExistsError:
        if not cmp(temporary, path, shallow=False):
            raise ValueError(f"Checkpoint projection changed: {path}") from None
    finally:
        temporary.unlink()


def import_historical(args, data):
    if args.split != "test":
        raise ValueError("Historical full-set checkpoints only cover test")
    for label in args.labels:
        experiment, condition = HISTORICAL_CONDITIONS[label]
        directory = arm_dir(args, label)
        folder = args.runs / experiment / condition
        pin(directory / "run.json", dict(mode="historical", provenance=str(folder),
                                        model=args.model, config={"condition": condition}))
        for name, samples in data.items():
            parts = sorted((folder / name).glob("replica*_part_*.jsonl"))
            records = checked_rows(parts, samples, args.model, condition, allow_extra=True)
            pin_rows(directory / name / "subset.jsonl", records)
            print(f"{label} {name}: verified historical projection of {len(records)} rows", flush=True)


def project_completed_run(args, data):
    if args.from_out.resolve() == args.out.resolve():
        raise ValueError("Projection requires distinct source and destination output directories")
    source_data = cohort(args, args.from_out)
    source = args.from_out / args.split / arm_dir(args, args.from_label or args.label).name
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    destination = arm_dir(args, args.label)
    manifest = json.loads((args.from_out / args.split / "cohort.json").read_text(encoding="utf-8"))
    pin(destination / "run.json", dict(run, mode="projected", projection_source=str(source.resolve()),
                                       projection_source_cohort_sha256={
                                           name: entry["sha256"] for name, entry in manifest["datasets"].items()
                                       }))
    for name, samples in data.items():
        complete = checked_rows((source / name).glob("*.jsonl"), source_data[name],
                                run["model"], run["config"]["condition"])
        lookup = {row["sample_id"]: row for row in complete}
        projected = [lookup[row.sample_id] for row in samples]
        if any(any(row[field] != value for field, value in sample.model_dump().items())
               for sample, row in zip(samples, projected)):
            raise ValueError(f"Destination cohort metadata differs from source cohort: {name}")
        pin_rows(destination / name / "subset.jsonl", projected)
        print(f"{args.label} {name}: {len(projected)} rows from {len(complete)} verified source predictions",
              flush=True)


def observed(records):
    from thermoharness.workspace import box_iou

    for row in records:
        answered = row["answered"]
        if row["task_type"] == "grounding":
            row["iou"] = box_iou(row["answer_bbox"], row["bbox_1000"]) if answered else 0
            correct = row["iou"] >= .5
        else:
            correct = bool(answered and row["prediction"] == row["ground_truth_answer"])
        if correct != row["correct"]:
            raise ValueError(f"Stored accuracy conflicts with reproduced scoring: {row['sample_id']}")
    return [int(row["correct"]) for row in records]


def skill_units(records):
    blocks = defaultdict(list)
    for row in records:
        blocks[(row["group_id"], row["entry_id"], row["skill_type"])].append(row["correct"])
    return {key: int(all(values)) for key, values in blocks.items()}


def interval(draws):
    from thermoharness.metrics import quantile

    return [quantile(draws, .025), quantile(draws, .975)]


def bootstrap(values, groups, strata, n_boot, seed):
    clusters = defaultdict(lambda: [0, 0])
    for value, group, stratum in zip(values, groups, strata):
        totals = clusters[stratum, group]
        totals[0] += value
        totals[1] += 1
    by_stratum = defaultdict(list)
    for (stratum, _), item in sorted(clusters.items()):
        by_stratum[stratum].append(item)
    rng = random.Random(seed)
    estimates = []
    for _ in range(n_boot):
        draw = [item for population in by_stratum.values()
                for item in rng.choices(population, k=len(population))]
        estimates.append(sum(item[0] for item in draw) / sum(item[1] for item in draw))
    return estimates


def outcome(records, values, n_boot, seed):
    groups = [row["group_id"] for row in records]
    strata = [row["source"] if row["dataset"] == "rgbt_ground" else "" for row in records]
    estimates = bootstrap(values, groups, strata, n_boot, seed)
    return mean(values), estimates


def per_arm(records, correctness, n_boot, seed):
    accuracy, draws = outcome(records, correctness, n_boot, seed)
    result = dict(n=len(records), correct=sum(correctness), answered=sum(row["answered"] for row in records),
                  accuracy=accuracy, accuracy_ci95=interval(draws),
                  tools=sum(len(row["executed_tools"]) for row in records),
                  mean_visual_tokens=mean(row["visual_tokens"] for row in records),
                  mean_latency_ms=mean(row["latency_ms"] for row in records))
    if records[0]["dataset"] == "rgbth":
        blocks = skill_units(records)
        result["sacc"] = mean(blocks.values())
        result["sacc_blocks"] = len(blocks)
        result["sacc_ci95"] = interval(bootstrap(
            list(blocks.values()), [key[0] for key in blocks], [""] * len(blocks), n_boot, seed,
        ))
        result["by_modality"] = {}
        for mode in sorted({row["modality_scope"] for row in records}):
            subset = [row for row in records if row["modality_scope"] == mode]
            skills = skill_units(subset)
            result["by_modality"][mode] = dict(n=len(subset), accuracy=mean(row["correct"] for row in subset),
                                                 sacc=mean(skills.values()), blocks=len(skills))
    if records[0]["dataset"] == "rgbt_ground":
        result["mean_iou"], ious = outcome(records, [row["iou"] for row in records], n_boot, seed)
        result["mean_iou_ci95"] = interval(ious)
        result["by_source"] = {}
        for source in sorted({row["source"] for row in records}):
            subset = [row for row in records if row["source"] == source]
            result["by_source"][source] = dict(n=len(subset), correct=sum(row["correct"] for row in subset),
                                               accuracy=mean(row["correct"] for row in subset),
                                               mean_iou=mean(row["iou"] for row in subset))
    return result, draws


def change_by_arm(candidate, baseline, pairs, n_boot, seed):
    differences = [c - b for c, b in pairs]
    delta, draws = outcome(candidate, differences, n_boot, seed)
    result = dict(delta_accuracy_pp=100 * delta, delta_accuracy_ci95_pp=interval([100 * x for x in draws]),
                  gained=differences.count(1), lost=differences.count(-1))
    if candidate[0]["dataset"] == "rgbth":
        new, old = skill_units(candidate), skill_units(baseline)
        if set(new) != set(old):
            raise ValueError("RGB-Th skill blocks differ")
        block_deltas = [new[key] - old[key] for key in new]
        result["delta_sacc_pp"] = 100 * mean(block_deltas)
        result["delta_sacc_ci95_pp"] = interval([
            100 * x for x in bootstrap(block_deltas, [key[0] for key in new], [""] * len(new), n_boot, seed)
        ])
    if candidate[0]["dataset"] == "rgbt_ground":
        delta, iou_draws = outcome(candidate, [new["iou"] - old["iou"] for new, old in zip(candidate, baseline)],
                                   n_boot, seed)
        result["delta_mean_iou"] = delta
        result["delta_mean_iou_ci95"] = interval(iou_draws)
    return result, draws


def summarize(args, data):
    if args.bootstrap < 1:
        raise ValueError("Expected positive bootstrap resample count")
    if args.candidate in args.baselines or len(set(args.baselines)) != len(args.baselines):
        raise ValueError("Comparison arms must be distinct")
    labels = [args.candidate, *args.baselines]
    datasets = selected_datasets(args, data)
    metrics = {label: {} for label in labels}
    comparisons = {label: {} for label in args.baselines}
    provenance = {}
    absolute_draws = defaultdict(list)
    paired_draws = defaultdict(list)
    for index, name in enumerate(datasets):
        samples = data[name]
        records_by_label = {}
        observations_by_label = {}
        seed = args.bootstrap_seed + index
        for label in labels:
            directory = arm_dir(args, label)
            run = json.loads((directory / "run.json").read_text())
            provenance[label] = run
            records = checked_rows((directory / name).glob("*.jsonl"), samples,
                                   run["model"], run["config"]["condition"])
            obs = observed(records)
            records_by_label[label] = records
            observations_by_label[label] = obs
            result, draws = per_arm(records, obs, args.bootstrap, seed)
            metrics[label][name] = result
            absolute_draws[label].append(draws)
        if len({config["model"] for config in provenance.values()}) != 1:
            raise ValueError("Comparison arms must use the same model identifier")
        for label in args.baselines:
            pairs = zip(observations_by_label[args.candidate], observations_by_label[label])
            result, draws = change_by_arm(records_by_label[args.candidate], records_by_label[label], pairs,
                                          args.bootstrap, seed)
            comparisons[label][name] = result
            paired_draws[label].append(draws)
    for label, draws in absolute_draws.items():
        metrics[label]["macro"] = dict(accuracy=mean(metrics[label][name]["accuracy"] for name in datasets),
                                       accuracy_ci95=interval(list(map(mean, zip(*draws)))))
    for label, draws in paired_draws.items():
        comparisons[label]["macro"] = dict(
            delta_accuracy_pp=mean(comparisons[label][name]["delta_accuracy_pp"] for name in datasets),
            delta_accuracy_ci95_pp=interval([100 * mean(x) for x in zip(*draws)]),
        )
    output = dict(split=args.split, datasets=datasets, candidate=args.candidate, arms=provenance, metrics=metrics,
                  candidate_minus_baseline=comparisons, bootstrap=dict(draws=args.bootstrap, seed=args.bootstrap_seed,
                  rule="Paired blocks, RGB-Th scene, DV-500 image, Ground image stratified by source"))
    manifest = json.loads((args.out / args.split / "cohort.json").read_text(encoding="utf-8"))
    if "rgbth_pair_fold" in manifest:
        output["rgbth_pair_fold"] = manifest["rgbth_pair_fold"]
    path = args.report or args.out / args.split / f"comparison_{args.candidate}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


def request_timeout(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite timeout in seconds")
    return seconds


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--code-root", type=Path, default=DEFAULT_CODE)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    ground_size = prepare.add_mutually_exclusive_group()
    ground_size.add_argument("--ground-count", type=int, default=384)
    ground_size.add_argument("--ground-full", action="store_true",
                             help="Use all official Ground test expressions")
    ground_size.add_argument("--rgbth-pair-fold", choices=("development", "confirmation"),
                             help="Freeze only a fixed scene fold of the RGB-Th paired questions")
    prepare.add_argument("--seed", type=int, default=2026121201)
    prepare.add_argument("--exclude-test-manifest", type=Path)
    run = sub.add_parser("run")
    run.add_argument("--label", required=True)
    run.add_argument("--condition", type=lambda name: name.replace("thermovista_v", "thermoharness_v", 1),
                   choices=CONDITIONS, default="thermoharness_v9")
    run.add_argument("--datasets", nargs="+", choices=DATASETS)
    run.add_argument("--endpoints", nargs="+", required=True)
    run.add_argument("--concurrency", type=int, default=8)
    run.add_argument("--request-timeout", type=request_timeout, default=120.0,
                     help="Timeout in seconds for each model request (default 120)")
    run.add_argument("--model", default="Qwen3-VL-8B-Instruct")
    run.add_argument("--config", type=Path)
    run.add_argument("--config-overrides", default="{}")
    run.add_argument("--guided-json", action=argparse.BooleanOptionalAction, default=True)
    historical = sub.add_parser("historical")
    historical.add_argument("--runs", required=True, type=Path)
    historical.add_argument("--labels", nargs="+", choices=tuple(HISTORICAL_CONDITIONS),
                            default=list(HISTORICAL_CONDITIONS))
    historical.add_argument("--model", default="Qwen3-VL-8B-Instruct")
    project = sub.add_parser("project")
    project.add_argument("--from-out", required=True, type=Path)
    project.add_argument("--from-label")
    project.add_argument("--label", required=True)
    report = sub.add_parser("summarize")
    report.add_argument("--candidate", required=True)
    report.add_argument("--baselines", nargs="+", required=True)
    report.add_argument("--datasets", nargs="+", choices=DATASETS)
    report.add_argument("--bootstrap", type=int, default=5000)
    report.add_argument("--bootstrap-seed", type=int, default=2026121202)
    report.add_argument("--report", type=Path)
    return parser


def main():
    args = options().parse_args()
    args.code_root = args.code_root.resolve()
    sys.path.insert(0, str(args.code_root))
    import thermoharness

    if Path(thermoharness.__file__).resolve().parent.parent != args.code_root:
        raise ValueError("Invoke this script directly when selecting another checkout with --code-root")
    data = cohort(args)
    if args.action == "run":
        args.config = args.config or args.code_root / "thermoharness/configs/default.yaml"
        asyncio.run(run_condition(args, data))
    if args.action == "historical":
        import_historical(args, data)
    if args.action == "project":
        project_completed_run(args, data)
    if args.action == "summarize":
        summarize(args, data)


if __name__ == "__main__":
    main()
