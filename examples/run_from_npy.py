import argparse
from pathlib import Path

import numpy as np

from paretoflow import ParetoFlow, Task


class NpyTask(Task):
    def __init__(
        self,
        name,
        x_path,
        y_path,
        xl=None,
        xu=None,
        is_discrete=False,
        normalize_x=True,
        normalize_y=True,
        normalization_method="z_score",
    ):
        x = np.load(x_path)
        y = np.load(y_path)

        if xl is None:
            xl = np.min(x, axis=0)
        if xu is None:
            xu = np.max(x, axis=0)

        super().__init__(
            task_name=name,
            input_x=x,
            input_y=y,
            x_lower_bound=np.asarray(xl),
            x_upper_bound=np.asarray(xu),
            is_discrete=is_discrete,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
            normalization_method=normalization_method,
        )

    def evaluate(self, x):
        return None


def parse_vector(value):
    if value is None:
        return None
    return np.asarray([float(item) for item in value.split(",")], dtype=np.float32)


def infer_tasks_from_dir(data_dir):
    data_dir = Path(data_dir)
    tasks = []
    for x_path in sorted(data_dir.glob("*-x-0.npy")):
        name = x_path.name[: -len("-x-0.npy")]
        y_path = data_dir / f"{name}-y-0.npy"
        if y_path.exists():
            tasks.append((name, x_path, y_path))
    return tasks


def run_one(args, name, x_path, y_path):
    task = NpyTask(
        name=name,
        x_path=x_path,
        y_path=y_path,
        xl=parse_vector(args.xl),
        xu=parse_vector(args.xu),
        is_discrete=args.discrete,
        normalize_x=not args.no_normalize_x,
        normalize_y=not args.no_normalize_y,
        normalization_method=args.normalization,
    )

    sampler = ParetoFlow(task=task)
    res_x, res_y = sampler.sample(
        T=args.steps,
        num_solutions=args.num_solutions,
        K=args.neighbors,
        gamma=args.gamma,
        sobol_seed=args.seed,
        crossover_strength=args.crossover_strength,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        mutation_patience=args.mutation_patience,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{name}_x.npy", res_x)
    np.save(out_dir / f"{name}_y.npy", res_y)
    print(f"[{name}] saved {res_x.shape} designs to {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Run ParetoFlow directly from .npy datasets."
    )
    parser.add_argument("--name", default=None)
    parser.add_argument("--x", default=None, help="Path to x.npy")
    parser.add_argument("--y", default=None, help="Path to y.npy")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing pairs named <task>-x-0.npy and <task>-y-0.npy",
    )
    parser.add_argument("--out-dir", default="generated_samples")
    parser.add_argument("--xl", default=None, help="Comma-separated lower bounds")
    parser.add_argument("--xu", default=None, help="Comma-separated upper bounds")
    parser.add_argument("--discrete", action="store_true")
    parser.add_argument("--normalization", choices=["z_score", "min_max"], default="z_score")
    parser.add_argument("--no-normalize-x", action="store_true")
    parser.add_argument("--no-normalize-y", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--num-solutions", type=int, default=256)
    parser.add_argument("--neighbors", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crossover-strength", type=float, default=0.1)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--mutation-scale", type=float, default=0.03)
    parser.add_argument("--mutation-patience", type=int, default=2)
    args = parser.parse_args()

    if args.data_dir:
        tasks = infer_tasks_from_dir(args.data_dir)
        if not tasks:
            raise FileNotFoundError(
                f"No <task>-x-0.npy / <task>-y-0.npy pairs found in {args.data_dir}"
            )
        for name, x_path, y_path in tasks:
            run_one(args, name, x_path, y_path)
        return

    if args.x is None or args.y is None:
        raise ValueError("Provide either --data-dir or both --x and --y")

    name = args.name or Path(args.x).stem.replace("-x-0", "").replace("_x", "")
    run_one(args, name, Path(args.x), Path(args.y))


if __name__ == "__main__":
    main()
