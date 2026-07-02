import argparse
import csv
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from pymoo.util.misc import find_duplicates
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument(
    "--offline-moo-dir",
    default=str(ROOT / "offline_moo")
    if (ROOT / "offline_moo").exists()
    else str(EXPERIMENTS_DIR / "offline_moo"),
)
_pre_args, _ = _pre_parser.parse_known_args()
OFFLINE_MOO_DIR = Path(_pre_args.offline_moo_dir).resolve()
for path in (str(EXPERIMENTS_DIR), str(ROOT), str(OFFLINE_MOO_DIR)):
    while path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OFFLINE_MOO_DIR))

import off_moo_bench as ob
from off_moo_bench.evaluation.metrics import hv
from off_moo_bench.task_set import (
    ALLTASKSDICT,
    CONTINUOUSTASKS,
    MONAS,
    MORL,
    MOCO,
    RESuite,
    ScientificDesign,
    SyntheticFunction,
)

from paretoflow import FlowMatching, MultipleModels, ParetoFlow, Task, VectorFieldNet
from paretoflow.flow import train_flow_matching
from paretoflow.multiple_model_predictor import train_proxies


TASK_GROUPS = {
    "synthetic": SyntheticFunction,
    "monas": MONAS,
    "moco": MOCO,
    "morl": MORL,
    "scientific": ScientificDesign,
    "re": RESuite,
    "continuous": CONTINUOUSTASKS,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def calc_crowding_distance(f):
    f = np.asarray(f)
    if len(f) == 0:
        return np.asarray([])
    n_points, n_obj = f.shape
    order = np.argsort(f, axis=0)
    sorted_f = np.take_along_axis(f, order, axis=0)
    span = sorted_f[-1] - sorted_f[0]
    span[span == 0] = np.nan
    distance = np.zeros((n_points, n_obj))
    distance[order[0], np.arange(n_obj)] = np.inf
    distance[order[-1], np.arange(n_obj)] = np.inf
    if n_points > 2:
        normalized_gap = (sorted_f[2:] - sorted_f[:-2]) / span
        normalized_gap[np.isnan(normalized_gap)] = 0.0
        middle_order = order[1:-1]
        for obj in range(n_obj):
            distance[middle_order[:, obj], obj] = normalized_gap[:, obj]
    return np.mean(distance, axis=1)


def get_nondominated_indices(y, num_ret):
    fronts = NonDominatedSorting().do(y, n_stop_if_ranked=num_ret)
    selected = []
    for front in fronts:
        if len(selected) + len(front) <= num_ret:
            selected.extend(int(i) for i in front)
            continue
        n_keep = num_ret - len(selected)
        f = y[front]
        unique = np.where(np.logical_not(find_duplicates(f, epsilon=1e-32)))[0]
        crowding = np.zeros(len(front))
        crowding[unique] = calc_crowding_distance(f[unique])
        keep = np.argsort(crowding)[-n_keep:]
        selected.extend(int(front[i]) for i in keep)
        break
    return selected


def get_quantile_solutions(y, quantile):
    assert 0 < quantile < 1
    n_remove = int(len(y) * (1 - quantile))
    if n_remove <= 0:
        return y
    remove = get_nondominated_indices(y, n_remove)
    keep = np.ones(len(y), dtype=bool)
    keep[remove] = False
    return y[keep]


class PreparedOfflineMooTask(Task):
    def __init__(self, name, x, y, xl, xu, offline_task):
        super().__init__(
            task_name=name,
            input_x=x,
            input_y=y,
            x_lower_bound=xl,
            x_upper_bound=xu,
            is_discrete=False,
            normalize_x=False,
            normalize_y=False,
        )
        self.offline_task = offline_task

    def evaluate(self, x):
        return self.offline_task.predict(x)


def resolve_task_name(name):
    if name in ALLTASKSDICT:
        return ALLTASKSDICT[name]
    if name.lower() in ALLTASKSDICT:
        return ALLTASKSDICT[name.lower()]
    return name


def expand_tasks(task_names, task_groups):
    expanded = []
    for group in task_groups:
        if group not in TASK_GROUPS:
            raise ValueError(f"Unknown group '{group}'. Options: {sorted(TASK_GROUPS)}")
        expanded.extend(TASK_GROUPS[group])
    expanded.extend(resolve_task_name(name) for name in task_names)
    return list(dict.fromkeys(expanded))


def discover_tasks_from_data(offline_moo_dir):
    data_dir = Path(offline_moo_dir) / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    tasks = []
    for task_dir in sorted(path for path in data_dir.iterdir() if path.is_dir()):
        alias = task_dir.name.lower()
        x_path = task_dir / f"{alias}-x-0.npy"
        y_path = task_dir / f"{alias}-y-0.npy"
        if x_path.exists() and y_path.exists():
            tasks.append(resolve_task_name(alias))
    return list(dict.fromkeys(tasks))


def finite_min_max(x):
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    xl = np.min(x, axis=0)
    xu = np.max(x, axis=0)
    same = np.isclose(xl, xu)
    xl[same] -= 1.0
    xu[same] += 1.0
    return xl.astype(np.float32), xu.astype(np.float32)


def prepare_offline_task(task_name, normalization=True, max_samples=None):
    offline_task = ob.make(task_name)
    original_x = offline_task.x.copy()
    y = offline_task.y.copy()

    if max_samples is not None and max_samples > 0 and len(original_x) > max_samples:
        original_x = original_x[:max_samples]
        y = y[:max_samples]

    x = original_x
    logits_shape = None
    needs_to_integers = False

    if offline_task.is_discrete:
        x = offline_task.to_logits(x)
        logits_shape = x.shape[1:]
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        needs_to_integers = True
    elif offline_task.is_sequence:
        x = offline_task.to_logits(x)
        logits_shape = x.shape[1:]
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        needs_to_integers = True
    elif x.ndim > 2:
        logits_shape = x.shape[1:]
        x = x.reshape(x.shape[0], -1)

    x = x.astype(np.float32)
    y = y.astype(np.float32)

    if normalization:
        x = offline_task.normalize_x(x)
        y = offline_task.normalize_y(y)

    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    xl, xu = finite_min_max(x)

    pf_task = PreparedOfflineMooTask(task_name, x, y, xl, xu, offline_task)
    meta = {
        "logits_shape": logits_shape,
        "needs_to_integers": needs_to_integers,
        "normalization": normalization,
    }
    return pf_task, meta


def recover_designs(x_model_space, pf_task, meta):
    x = x_model_space
    offline_task = pf_task.offline_task

    if meta["normalization"]:
        x = offline_task.denormalize_x(x)

    if meta["needs_to_integers"]:
        if meta["logits_shape"] is not None:
            x = x.reshape((x.shape[0],) + tuple(meta["logits_shape"]))
        x = offline_task.to_integers(x)

    return x


def maybe_load_models(args, pf_task):
    task_name = pf_task.name
    model_name = f"{task_name}-seed-{args.seed}"
    fm_path = Path(args.fm_store_path) / f"{model_name}.model"
    proxy_paths = [
        Path(args.proxies_store_path)
        / f"MultipleModels-Vanilla-{model_name}-{i}.pt"
        for i in range(pf_task.n_obj)
    ]

    if args.reuse_models and fm_path.exists() and all(path.exists() for path in proxy_paths):
        fm_model = torch.load(
            fm_path, map_location="cpu", weights_only=False
        )
        proxies = MultipleModels(
            n_dim=pf_task.input_x.shape[1],
            n_obj=pf_task.input_y.shape[1],
            train_mode="Vanilla",
            hidden_size=[2048, 2048],
            save_dir=args.proxies_store_path,
            save_prefix=f"MultipleModels-Vanilla-{model_name}",
        )
        proxies.load()
        return fm_model, proxies

    validation_size = min(args.validation_size, max(1, pf_task.input_x.shape[0] - 1))
    _, _, fm_model = train_flow_matching(
        pf_task.input_x,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        model_name,
        store_path=args.fm_store_path,
        validation_size=validation_size,
        batch_size=args.fm_batch_size,
        lr=args.fm_lr,
        fm_sampling_steps=args.fm_sampling_steps,
        fm_sigma=args.fm_sigma,
        hidden_size=args.fm_hidden_size,
        patience=args.fm_patience,
        epochs=args.fm_epochs,
    )
    _, proxies = train_proxies(
        pf_task.input_x,
        pf_task.input_y,
        model_name,
        save_dir=args.proxies_store_path,
        proxy_lr=args.proxy_lr,
        proxy_lr_decay=args.proxy_lr_decay,
        n_epochs=args.proxy_epochs,
        proxies_val_ratio=args.proxy_val_ratio,
        proxies_batch_size=args.proxy_batch_size,
    )
    return fm_model, proxies


def evaluate_hv(task_name, offline_task, y, num_solutions):
    visible = np.ones(len(y), dtype=bool)
    visible[np.where(np.logical_or(np.isinf(y), np.isnan(y)))[0]] = False
    y = y[visible]

    y_75 = get_quantile_solutions(y, 0.75) if len(y) else y
    y_50 = get_quantile_solutions(y, 0.50) if len(y) else y

    nadir = offline_task.nadir_point
    y_mm = offline_task.normalize_y(y, normalization_method="min-max")
    y_75_mm = offline_task.normalize_y(y_75, normalization_method="min-max")
    y_50_mm = offline_task.normalize_y(y_50, normalization_method="min-max")
    nadir_mm = offline_task.normalize_y(nadir, normalization_method="min-max")
    _, d_best = offline_task.get_N_non_dominated_solutions(
        N=num_solutions, return_x=False, return_y=True
    )
    d_best_mm = offline_task.normalize_y(d_best, normalization_method="min-max")

    return {
        "hypervolume/D(best)": float(hv(nadir_mm, d_best_mm, task_name)),
        "hypervolume/100th": float(hv(nadir_mm, y_mm, task_name)),
        "hypervolume/75th": float(hv(nadir_mm, y_75_mm, task_name)),
        "hypervolume/50th": float(hv(nadir_mm, y_50_mm, task_name)),
    }


def save_results(out_dir, x_model, x_design, y_oracle, y_proxy, hv_results):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "x_model_space.npy", x_model)
    np.save(out_dir / "x.npy", x_design)
    np.save(out_dir / "y_predict.npy", y_oracle)
    np.save(out_dir / "y_proxy.npy", y_proxy)

    with open(out_dir / "hv_results.json", "w") as f:
        json.dump(hv_results, f, indent=2)

    with open(out_dir / "hv_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hv_results.keys()))
        writer.writeheader()
        writer.writerow(hv_results)


def run_task(args, task_name):
    print(f"\n=== Running {task_name} | seed={args.seed} ===")
    set_seed(args.seed)
    pf_task, meta = prepare_offline_task(
        task_name,
        normalization=not args.no_normalization,
        max_samples=args.max_samples,
    )
    print(
        f"Prepared data: x={pf_task.input_x.shape}, y={pf_task.input_y.shape}, "
        f"discrete/sequence={meta['needs_to_integers']}"
    )

    fm_model, proxies = maybe_load_models(args, pf_task)
    sampler = ParetoFlow(
        task=pf_task,
        load_pretrained_fm=True,
        load_pretrained_proxies=True,
        fm_model=fm_model,
        proxies=proxies,
    )
    x_model, y_proxy = sampler.sample(
        T=args.steps,
        num_solutions=args.num_solutions,
        K=args.neighbors,
        gamma=args.gamma,
        sobol_seed=args.seed,
        crossover_strength=args.crossover_strength,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        mutation_patience=args.mutation_patience,
        cola_conflict_boundary=args.cola_conflict_boundary,
        cola_conflict_strength=args.cola_conflict_strength,
    )

    x_design = recover_designs(x_model, pf_task, meta)
    y_oracle = pf_task.offline_task.predict(x_design)
    if y_oracle.shape[0] != x_design.shape[0]:
        y_oracle = y_oracle.T
    y_oracle = np.nan_to_num(y_oracle, nan=0.0, posinf=1.0, neginf=-1.0)

    try:
        hv_results = evaluate_hv(
            task_name, pf_task.offline_task, y_oracle, args.num_solutions
        )
    except Exception as exc:
        print(f"[warn] HV evaluation failed for {task_name}: {exc}")
        hv_results = {"error": str(exc)}

    out_dir = Path(args.results_dir) / task_name / f"seed_{args.seed}"
    save_results(out_dir, x_model, x_design, y_oracle, y_proxy, hv_results)
    print(f"Saved results to {out_dir}")
    if "hypervolume/100th" in hv_results:
        print(f"HV 100th: {hv_results['hypervolume/100th']:.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the package ParetoFlow sampler on offline_moo tasks."
        ,
        parents=[_pre_parser],
    )
    parser.add_argument("--task", nargs="*", default=["zdt2"])
    parser.add_argument("--group", nargs="*", default=[])
    parser.add_argument(
        "--tasks-from-data",
        action="store_true",
        help="Run every task that has <task>/<task>-x-0.npy and y-0.npy in offline_moo/data.",
    )
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--results-dir", default="results/offline_moo_paretoflow")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--no-normalization", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Log a failed task/seed and continue with the remaining runs.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Use only the first N offline samples; useful for smoke tests.",
    )

    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--num-solutions", type=int, default=256)
    parser.add_argument("--neighbors", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--crossover-strength", type=float, default=0.1)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--mutation-scale", type=float, default=0.03)
    parser.add_argument("--mutation-patience", type=int, default=2)
    parser.add_argument(
        "--cola-conflict-boundary",
        type=float,
        default=0.0,
        help=(
            "COLA-style cosine conflict boundary c for neighboring preference "
            "guidance directions. Directions with cosine < c are corrected."
        ),
    )
    parser.add_argument(
        "--cola-conflict-strength",
        type=float,
        default=0.0,
        help=(
            "Strength in [0,1] for COLA-inspired conflict-aware guidance. "
            "0 disables it and recovers the original EvoFlow sampler."
        ),
    )

    parser.add_argument("--fm-store-path", default="saved_fm_models/")
    parser.add_argument("--proxies-store-path", default="saved_proxies/")
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--fm-epochs", type=int, default=102)
    parser.add_argument("--fm-patience", type=int, default=20)
    parser.add_argument("--fm-batch-size", type=int, default=64)
    parser.add_argument("--fm-lr", type=float, default=1e-3)
    parser.add_argument("--fm-sampling-steps", type=int, default=1000)
    parser.add_argument("--fm-sigma", type=float, default=0.0)
    parser.add_argument("--fm-hidden-size", type=int, default=512)
    parser.add_argument("--proxy-epochs", type=int, default=200)
    parser.add_argument("--proxy-batch-size", type=int, default=32)
    parser.add_argument("--proxy-lr", type=float, default=1e-3)
    parser.add_argument("--proxy-lr-decay", type=float, default=0.98)
    parser.add_argument("--proxy-val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    if args.list_tasks:
        for alias, full_name in sorted(ALLTASKSDICT.items()):
            print(f"{alias}: {full_name}")
        print("\nGroups:", ", ".join(sorted(TASK_GROUPS)))
        return

    if args.tasks_from_data:
        task_names = discover_tasks_from_data(OFFLINE_MOO_DIR)
    else:
        task_names = expand_tasks(args.task, args.group)

    seeds = args.seeds if args.seeds else [args.seed]
    failures = []
    for seed in seeds:
        args.seed = seed
        for task_name in task_names:
            try:
                run_task(args, task_name)
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                message = {
                    "task": task_name,
                    "seed": seed,
                    "error": repr(exc),
                }
                failures.append(message)
                print(f"[ERROR] {task_name}, seed={seed}: {exc}")
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

    if failures:
        failure_path = Path(args.results_dir) / "failures.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        with open(failure_path, "w") as f:
            json.dump(failures, f, indent=2)
        print(f"Completed with {len(failures)} failures. See {failure_path}")


if __name__ == "__main__":
    main()
