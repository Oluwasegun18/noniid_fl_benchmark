from pathlib import Path
import argparse
import json
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Extract completed Optuna search results "
            "for one dataset from a local search_outputs tree."
        )
    )

    p.add_argument(
        "--search-root",
        type=Path,
        default=Path("search_outputs"),
        help="Root directory containing search output scenarios.",
    )

    p.add_argument(
        "--dataset",
        required=True,
        choices=[
            "cifar10",
            "cifar100",
            "covtype",
            "femnist",
            "shakespeare",
        ],
        help="Dataset to extract.",
    )

    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output directory. "
            "Default: extracted_results/<dataset>"
        ),
    )

    p.add_argument(
        "--scenario-pattern",
        default=None,
        help=(
            "Optional substring used to further filter "
            "scenario directory names."
        ),
    )

    p.add_argument(
        "--include-smoke",
        action="store_true",
        help="Include scenario directories containing 'smoke'.",
    )

    return p.parse_args()


def read_json(path):
    if not path.exists():
        return {}

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        print(f"[WARN] Failed to read {path}: {exc}")
        return {}


def parse_parameters_json(value):
    if pd.isna(value):
        return {}

    try:
        return json.loads(str(value))
    except Exception:
        return {}


def infer_case(scenario):
    s = scenario.lower()

    if "highly_non_iid" in s:
        return "highly_non_iid"

    if "mildly_non_iid" in s:
        return "mildly_non_iid"

    if "iid_like" in s:
        return "iid_like"

    if "natural" in s:
        return "natural"

    return "unknown"


def scenario_matches_dataset(scenario, dataset):
    return scenario.lower().startswith(
        dataset.lower() + "_"
    ) or scenario.lower() == dataset.lower()


def main():
    args = parse_args()

    search_root = args.search_root.resolve()

    if args.output is None:
        output_dir = (
            Path("extracted_results")
            / args.dataset
        )
    else:
        output_dir = args.output

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_trials_file = (
        output_dir
        / f"{args.dataset}_completed_search_trials.csv"
    )

    best_runs_file = (
        output_dir
        / f"{args.dataset}_best_search_runs.csv"
    )

    status_file = (
        output_dir
        / f"{args.dataset}_search_status.csv"
    )

    all_trial_rows = []
    best_rows = []
    status_rows = []

    if not search_root.exists():
        raise FileNotFoundError(
            f"Search root does not exist: "
            f"{search_root}"
        )

    scenario_dirs = [
        p
        for p in search_root.iterdir()
        if p.is_dir()
        and scenario_matches_dataset(
            p.name,
            args.dataset,
        )
    ]

    if args.scenario_pattern:
        scenario_dirs = [
            p
            for p in scenario_dirs
            if args.scenario_pattern.lower()
            in p.name.lower()
        ]

    if not args.include_smoke:
        scenario_dirs = [
            p
            for p in scenario_dirs
            if "smoke" not in p.name.lower()
        ]

    print(
        f"\nDataset      : {args.dataset}"
    )
    print(
        f"Search root  : {search_root}"
    )
    print(
        f"Scenarios    : {len(scenario_dirs)}"
    )

    for scenario_dir in sorted(
        scenario_dirs
    ):
        scenario = scenario_dir.name
        case = infer_case(scenario)

        print(
            f"\n[SCENARIO] {scenario}"
        )

        for algorithm_dir in sorted(
            scenario_dir.iterdir()
        ):
            if not algorithm_dir.is_dir():
                continue

            algorithm = algorithm_dir.name

            trials_path = (
                algorithm_dir
                / "optuna_trials.csv"
            )

            summary_path = (
                algorithm_dir
                / "search_summary.json"
            )

            search_summary = read_json(
                summary_path
            )

            status_rows.append({
                "dataset": args.dataset,
                "case": case,
                "scenario": scenario,
                "algorithm": algorithm,
                "search_status":
                    search_summary.get(
                        "status"
                    ),
                "possible_configurations":
                    search_summary.get(
                        "possible_configurations"
                    ),
                "completed_trials":
                    search_summary.get(
                        "completed_trials"
                    ),
                "failed_trials":
                    search_summary.get(
                        "failed_trials"
                    ),
                "best_trial_number":
                    search_summary.get(
                        "best_trial_number"
                    ),
                "best_observed_validation_accuracy":
                    search_summary.get(
                        "best_observed_validation_accuracy"
                    ),
                "summary_exists":
                    summary_path.exists(),
                "trials_exists":
                    trials_path.exists(),
            })

            if not trials_path.exists():
                print(
                    f"  [MISS] {algorithm}: "
                    f"no optuna_trials.csv"
                )
                continue

            try:
                trials = pd.read_csv(
                    trials_path
                )
            except Exception as exc:
                print(
                    f"  [WARN] {algorithm}: {exc}"
                )
                continue

            if trials.empty:
                continue

            if "state" not in trials.columns:
                print(
                    f"  [WARN] {algorithm}: "
                    f"missing state column"
                )
                continue

            completed = trials[
                trials["state"]
                .astype(str)
                .str.upper()
                == "COMPLETE"
            ].copy()

            print(
                f"  {algorithm:<12} "
                f"complete={len(completed):4d} "
                f"total={len(trials):4d}"
            )

            if completed.empty:
                continue

            # Expand hyperparameter JSON
            if "parameters_json" in completed.columns:

                params = completed[
                    "parameters_json"
                ].apply(
                    parse_parameters_json
                )

                param_df = pd.json_normalize(
                    params
                )

                if not param_df.empty:
                    param_df.columns = [
                        f"param_{c}"
                        for c in param_df.columns
                    ]

                    completed = pd.concat(
                        [
                            completed.reset_index(
                                drop=True
                            ),
                            param_df.reset_index(
                                drop=True
                            ),
                        ],
                        axis=1,
                    )

            completed.insert(
                0,
                "algorithm",
                algorithm,
            )

            completed.insert(
                0,
                "scenario",
                scenario,
            )

            completed.insert(
                0,
                "case",
                case,
            )

            completed.insert(
                0,
                "dataset",
                args.dataset,
            )

            all_trial_rows.append(
                completed
            )

            # ------------------------------------------------
            # Locate best completed trial
            # ------------------------------------------------

            best_trial = None

            best_trial_number = (
                search_summary.get(
                    "best_trial_number"
                )
            )

            if (
                best_trial_number is not None
                and "trial_number"
                in completed.columns
            ):
                match = completed[
                    completed[
                        "trial_number"
                    ]
                    == best_trial_number
                ]

                if not match.empty:
                    best_trial = (
                        match.iloc[0]
                    )

            # fallback to max objective
            if (
                best_trial is None
                and "objective"
                in completed.columns
            ):
                tmp = completed.copy()

                tmp["objective"] = (
                    pd.to_numeric(
                        tmp["objective"],
                        errors="coerce",
                    )
                )

                valid = tmp[
                    tmp["objective"].notna()
                ]

                if not valid.empty:
                    idx = (
                        valid["objective"]
                        .idxmax()
                    )

                    best_trial = (
                        valid.loc[idx]
                    )

            if best_trial is None:
                continue

            row = {
                "dataset": args.dataset,
                "case": case,
                "scenario": scenario,
                "algorithm": algorithm,
                "search_status":
                    search_summary.get(
                        "status"
                    ),
                "possible_configurations":
                    search_summary.get(
                        "possible_configurations"
                    ),
                "completed_trials":
                    search_summary.get(
                        "completed_trials",
                        len(completed),
                    ),
                "failed_trials":
                    search_summary.get(
                        "failed_trials"
                    ),
            }

            wanted = [
                "trial_number",
                "objective",
                "val_accuracy",
                "test_accuracy",
                "macro_f1",
                "mean_local_loss",
                "cumulative_wall_time_sec",
                "total_comm_bytes",
                "run_gpu_energy_measured_j",
                "run_total_energy_hybrid_j",
                "termination_round",
                "stopping_reason",
                "parameters_json",
                "output_dirs",
            ]

            for col in wanted:
                if col in best_trial.index:
                    row[col] = (
                        best_trial[col]
                    )

            for col in completed.columns:
                if col.startswith("param_"):
                    row[col] = (
                        best_trial.get(col)
                    )

            best_rows.append(row)

    # ========================================================
    # Write output
    # ========================================================

    if all_trial_rows:
        all_trials_df = pd.concat(
            all_trial_rows,
            ignore_index=True,
            sort=False,
        )
    else:
        all_trials_df = pd.DataFrame()

    best_df = pd.DataFrame(
        best_rows
    )

    status_df = pd.DataFrame(
        status_rows
    )

    all_trials_df.to_csv(
        all_trials_file,
        index=False,
    )

    best_df.to_csv(
        best_runs_file,
        index=False,
    )

    status_df.to_csv(
        status_file,
        index=False,
    )

    print(
        "\n========================================"
    )
    print("EXTRACTION COMPLETE")
    print(
        "========================================"
    )

    print(
        f"Dataset                 : "
        f"{args.dataset}"
    )

    print(
        f"Completed trials        : "
        f"{len(all_trials_df)}"
    )

    print(
        f"Best search records     : "
        f"{len(best_df)}"
    )

    print(
        f"Algorithm status records: "
        f"{len(status_df)}"
    )

    print("\nFiles:")
    print(f"  {all_trials_file}")
    print(f"  {best_runs_file}")
    print(f"  {status_file}")


if __name__ == "__main__":
    main()