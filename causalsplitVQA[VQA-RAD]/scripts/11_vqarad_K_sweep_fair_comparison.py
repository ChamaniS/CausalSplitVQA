# ============================================================
# CausalSplit-VQA
# VQA-RAD K-SWEEP FAIR COMPARISON
# ============================================================

import csv
import json
import importlib.util
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ABLATION_SCRIPT = SCRIPT_DIR / "10_ablation_split_point_representations_VQARAD_10SEEDS.py"
STAGE4_SCRIPT = SCRIPT_DIR / "4_train_minimal_representation_corrected.py"

K_VALUES = [1, 2, 4, 8]
RUN_SEEDS = list(range(42, 52))
METHODS_COMPRESSED = [
    "Random features",
    "Grounding features",
    "Compression bottleneck",
    "Proposed CausalSplit-VQA",
]
OUTPUT_DIR_NAME = "step11_vqarad_K_sweep_fair_comparison"
RUN_FULL_Z_ONCE = True
RETRAIN_COMPRESSOR = True


def load_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from:\n{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    std = 0.0 if values.size == 1 else float(values.std(ddof=1))
    return {"mean": float(values.mean()), "std": std, "n": int(values.size)}


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def get_mcsr_checkpoint(stage4_module, k):
    path = Path(stage4_module.OUTPUT_DIR) / f"latent_mcsr_K{k}_best.pth"
    if not path.exists():
        raise FileNotFoundError(
            f"\nMissing K={k} Stage-4 checkpoint:\n{path}\n\n"
            "Run 4_train_minimal_representation_vqarad_single_split.py first."
        )
    return path


def load_mcsr_for_k(s4, checkpoint_path, feature_model, device):
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unexpected checkpoint format: {checkpoint_path}")
    if checkpoint.get("architecture", None) != "latent_mcsr":
        raise RuntimeError(f"Checkpoint is not latent_mcsr:\n{checkpoint_path}")

    checkpoint_dataset = checkpoint.get("dataset", None)
    if checkpoint_dataset is not None and str(checkpoint_dataset).strip().lower() not in {"vqa-rad", "vqarad"}:
        raise RuntimeError(f"Expected VQA-RAD checkpoint, got: {checkpoint_dataset}")

    k = int(checkpoint["num_latents"])
    config = checkpoint.get("model_config", {})
    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    ckpt_visual_dim = int(config.get("visual_dim", visual_dim))
    ckpt_question_dim = int(config.get("question_dim", question_dim))

    if visual_dim != ckpt_visual_dim:
        raise RuntimeError(f"Visual dim mismatch: feature model={visual_dim}, checkpoint={ckpt_visual_dim}")
    if question_dim != ckpt_question_dim:
        raise RuntimeError(f"Question dim mismatch: feature model={question_dim}, checkpoint={ckpt_question_dim}")

    num_heads = int(config.get("num_heads", getattr(s4, "NUM_HEADS", 4)))
    dropout = float(config.get("dropout", getattr(s4, "DROPOUT", 0.10)))

    mcsr = s4.MinimalCausalRepresentationLearner(
        visual_dim=visual_dim,
        question_dim=question_dim,
        num_latents=k,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)
    mcsr.load_state_dict(checkpoint["learner_state_dict"], strict=True)
    mcsr.eval()
    for p in mcsr.parameters():
        p.requires_grad = False
    return mcsr, checkpoint, dropout


def aggregate_results(all_runs):
    result = {}
    ks = sorted(set(int(run["k"]) for run in all_runs))
    for k in ks:
        result[str(k)] = {}
        k_runs = [run for run in all_runs if int(run["k"]) == int(k)]
        methods = sorted(set(method for run in k_runs for method in run["methods"].keys()))
        for method in methods:
            method_runs = [run["methods"][method] for run in k_runs if method in run["methods"]]
            summary = {
                "val_accuracy": mean_std([x["val_accuracy"] for x in method_runs]),
                "test_accuracy": mean_std([x["test_accuracy"] for x in method_runs]),
            }
            if method_runs:
                summary["communication"] = method_runs[0]["communication"]
            for client in ["C1", "C2", "C3"]:
                summary[f"{client}_test_accuracy"] = mean_std(
                    [x["per_client"][client]["accuracy"] for x in method_runs]
                )
            result[str(k)][method] = summary
    return result


def write_summary_csv(aggregate, csv_path):
    fieldnames = [
        "K", "Method", "Val mean (%)", "Val std (%)", "Test mean (%)", "Test std (%)",
        "C1 Test mean (%)", "C2 Test mean (%)", "C3 Test mean (%)",
        "Visual tokens", "Visual KiB/sample", "Total KiB/sample", "Visual reduction vs Full (%)",
    ]
    rows = []
    for k_str, methods in aggregate.items():
        for method, summary in methods.items():
            comm = summary.get("communication", {})
            rows.append({
                "K": int(k_str),
                "Method": method,
                "Val mean (%)": 100.0 * summary["val_accuracy"]["mean"],
                "Val std (%)": 100.0 * summary["val_accuracy"]["std"],
                "Test mean (%)": 100.0 * summary["test_accuracy"]["mean"],
                "Test std (%)": 100.0 * summary["test_accuracy"]["std"],
                "C1 Test mean (%)": 100.0 * summary["C1_test_accuracy"]["mean"],
                "C2 Test mean (%)": 100.0 * summary["C2_test_accuracy"]["mean"],
                "C3 Test mean (%)": 100.0 * summary["C3_test_accuracy"]["mean"],
                "Visual tokens": comm.get("num_visual_tokens", ""),
                "Visual KiB/sample": comm.get("visual_payload_kib_per_sample", ""),
                "Total KiB/sample": comm.get("total_split_payload_kib_per_sample", ""),
                "Visual reduction vs Full (%)": comm.get("visual_payload_reduction_vs_full_percent", ""),
            })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table(aggregate):
    print("\n" + "=" * 138)
    print("VQA-RAD K-SWEEP SUMMARY (mean +/- sample std across seeds)")
    print("=" * 138)
    print(f"{'K':>3} {'Method':<30} {'Val Acc (%)':>20} {'Test Acc (%)':>20} {'Visual KiB':>12} {'Total KiB':>12}")
    print("-" * 138)
    for k_str in sorted(aggregate.keys(), key=lambda x: int(x)):
        k = int(k_str)
        for method, summary in aggregate[k_str].items():
            vm = 100.0 * summary["val_accuracy"]["mean"]
            vs = 100.0 * summary["val_accuracy"]["std"]
            tm = 100.0 * summary["test_accuracy"]["mean"]
            ts = 100.0 * summary["test_accuracy"]["std"]
            comm = summary["communication"]
            print(
                f"{k:>3d} {method:<30} "
                f"{vm:>8.2f} +/- {vs:<7.2f} "
                f"{tm:>8.2f} +/- {ts:<7.2f} "
                f"{comm['visual_payload_kib_per_sample']:>12.2f} "
                f"{comm['total_split_payload_kib_per_sample']:>12.2f}"
            )
        print("-" * 138)


def main():
    print("\n" + "=" * 120)
    print("CAUSALSPLIT-VQA | VQA-RAD K={1,2,4,8} FAIR COMPARISON")
    print("=" * 120)

    if not ABLATION_SCRIPT.exists():
        raise FileNotFoundError(f"Missing existing ablation script:\n{ABLATION_SCRIPT}")
    if not STAGE4_SCRIPT.exists():
        raise FileNotFoundError(f"Missing Stage-4 script:\n{STAGE4_SCRIPT}")

    abl = load_module("vqarad_ablation_helpers", ABLATION_SCRIPT)
    s4 = load_module("vqarad_stage4_k_sweep", STAGE4_SCRIPT)

    abl.RUN_SEEDS = list(RUN_SEEDS)
    abl.NUM_SEEDS = len(RUN_SEEDS)
    abl.RETRAIN_COMPRESSOR_PER_SEED = RETRAIN_COMPRESSOR

    print("Training seeds:", RUN_SEEDS)
    print("Client partition seed:", abl.CLIENT_PARTITION_SEED)
    print("K values:", K_VALUES)

    base_script = None
    for candidate in abl.BASE_SPLITFED_CANDIDATES:
        if Path(candidate).exists():
            base_script = Path(candidate)
            break
    if base_script is None:
        raise FileNotFoundError(
            "Could not find any VQA-RAD SplitFed base script.\nExpected one of:\n"
            + "\n".join(str(x) for x in abl.BASE_SPLITFED_CANDIDATES)
        )

    print("\nUsing SplitFed base:", base_script)
    base = load_module("vqarad_splitfed_base", base_script)
    project_root = Path(base.PROJECT_ROOT)
    output_dir = project_root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading frozen ViT + DistilBERT + grounder...")
    feature_model = s4.FrozenFeatureModel().to(device)
    s4.load_grounder_checkpoint(feature_model, s4.GROUNDING_CHECKPOINT, device)
    feature_model.eval()
    for p in feature_model.parameters():
        p.requires_grad = False

    visual_dim = int(feature_model.vision_encoder.dim)
    question_dim = int(feature_model.question_encoder.dim)
    print("Visual dim:", visual_dim)
    print("Question dim:", question_dim)

    all_runs = []
    full_z_completed = False

    for k in K_VALUES:
        print("\n" + "#" * 120)
        print(f"K-SWEEP | K={k}")
        print("#" * 120)

        checkpoint_path = get_mcsr_checkpoint(s4, k)
        print("MCSR checkpoint:", checkpoint_path)
        mcsr, mcsr_checkpoint, mcsr_dropout = load_mcsr_for_k(
            s4=s4,
            checkpoint_path=checkpoint_path,
            feature_model=feature_model,
            device=device,
        )

        checkpoint_k = int(mcsr_checkpoint["num_latents"])
        if checkpoint_k != int(k):
            raise RuntimeError(f"Requested K={k}, checkpoint contains K={checkpoint_k}")

        train_raw, train_client_indices = abl.precompute_all_features(
            split="train", base=base, s4=s4, feature_model=feature_model, mcsr=mcsr, device=device
        )
        val_raw, _ = abl.precompute_all_features(
            split="validation", base=base, s4=s4, feature_model=feature_model, mcsr=mcsr, device=device
        )
        test_raw, _ = abl.precompute_all_features(
            split="test", base=base, s4=s4, feature_model=feature_model, mcsr=mcsr, device=device
        )

        num_source_tokens = int(train_raw.z_full.size(1))
        proposed_shape = list(train_raw.z_min.shape[1:])
        expected_shape = [int(k), int(visual_dim)]
        if proposed_shape != expected_shape:
            raise RuntimeError(f"K={k}: proposed Z_min shape {proposed_shape} != {expected_shape}")

        print("Full Z:", list(train_raw.z_full.shape[1:]))
        print("Z_min:", proposed_shape)

        del mcsr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for seed_index, run_seed in enumerate(RUN_SEEDS, start=1):
            print("\n" + "=" * 120)
            print(f"K={k} | SEED {seed_index}/{len(RUN_SEEDS)} | {run_seed}")
            print("=" * 120)

            abl.set_global_seed(run_seed)
            k_seed_dir = output_dir / f"K{k}" / f"seed_{run_seed}"
            k_seed_dir.mkdir(parents=True, exist_ok=True)

            compressor_path = k_seed_dir / f"generic_bottleneck_K{k}_seed{run_seed}.pth"
            if RETRAIN_COMPRESSOR and compressor_path.exists():
                compressor_path.unlink()

            compressor = abl.train_compressor(
                train_raw=train_raw,
                val_raw=val_raw,
                visual_dim=visual_dim,
                num_source_tokens=num_source_tokens,
                num_latents=k,
                checkpoint_path=compressor_path,
                device=device,
                run_seed=run_seed,
            )
            compressor.eval()
            for p in compressor.parameters():
                p.requires_grad = False

            methods_this_run = list(METHODS_COMPRESSED)
            if RUN_FULL_Z_ONCE and not full_z_completed:
                methods_this_run = ["Full features"] + methods_this_run

            run_result = {
                "k": int(k),
                "seed": int(run_seed),
                "mcsr_checkpoint": str(checkpoint_path),
                "methods": {},
            }

            for method in methods_this_run:
                print("\n" + "-" * 100)
                print(f"K={k} | SEED={run_seed} | METHOD={method}")
                print("-" * 100)

                abl.set_global_seed(run_seed)
                train_method = abl.build_method_dataset(
                    method=method, raw_dataset=train_raw, compressor=compressor, k=k, device=device
                )
                val_method = abl.build_method_dataset(
                    method=method, raw_dataset=val_raw, compressor=compressor, k=k, device=device
                )
                test_method = abl.build_method_dataset(
                    method=method, raw_dataset=test_raw, compressor=compressor, k=k, device=device
                )

                rep_shape = list(train_method.representation.shape[1:])
                num_visual_tokens = int(rep_shape[0])
                communication = abl.communication_profile(
                    num_visual_tokens=num_visual_tokens,
                    visual_dim=visual_dim,
                    question_dim=question_dim,
                    num_train_samples=len(train_method),
                    full_visual_tokens=num_source_tokens,
                )

                method_output_dir = k_seed_dir / "server_runs"
                splitfed = abl.run_splitfed_for_method(
                    method=method,
                    train_dataset=train_method,
                    val_dataset=val_method,
                    test_dataset=test_method,
                    train_client_indices=train_client_indices,
                    base=base,
                    s4=s4,
                    visual_dim=visual_dim,
                    question_dim=question_dim,
                    dropout=mcsr_dropout,
                    output_dir=method_output_dir,
                    device=device,
                    run_seed=run_seed,
                )

                run_result["methods"][method] = {
                    "representation_shape": rep_shape,
                    "val_accuracy": float(splitfed["validation"]["accuracy"]),
                    "test_accuracy": float(splitfed["test"]["accuracy"]),
                    "best_round": int(splitfed["best_round"]),
                    "per_client": splitfed["test"]["per_client"],
                    "communication": communication,
                    "server_checkpoint": splitfed["checkpoint"],
                }

                del train_method, val_method, test_method
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            all_runs.append(run_result)
            save_json(
                {
                    "experiment": "VQA-RAD_K_sweep_fair_comparison",
                    "K_values": K_VALUES,
                    "seeds": RUN_SEEDS,
                    "completed_runs": len(all_runs),
                    "runs": all_runs,
                },
                output_dir / "all_runs_progress.json",
            )

            del compressor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if RUN_FULL_Z_ONCE and not full_z_completed:
            full_z_completed = True

        del train_raw, val_raw, test_raw
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    full_z_by_seed = {}
    for run in all_runs:
        if "Full features" in run["methods"]:
            full_z_by_seed[int(run["seed"])] = run["methods"]["Full features"]
    for run in all_runs:
        if "Full features" not in run["methods"]:
            seed = int(run["seed"])
            if seed in full_z_by_seed:
                run["methods"]["Full features"] = full_z_by_seed[seed]

    aggregate = aggregate_results(all_runs)
    final_json = output_dir / "vqarad_K_sweep_mean_std.json"
    final_csv = output_dir / "vqarad_K_sweep_mean_std.csv"

    save_json(
        {
            "experiment": "VQA-RAD_K_sweep_fair_comparison",
            "K_values": K_VALUES,
            "seeds": RUN_SEEDS,
            "std_definition": "sample standard deviation across seeds, ddof=1",
            "fairness": {
                "fixed_image_disjoint_split": True,
                "fixed_client_partition": True,
                "same_server_architecture": True,
                "same_training_schedule": True,
                "same_K_for_compressed_methods": True,
                "generic_bottleneck_noncausal": True,
                "generic_bottleneck_retrained_per_seed": RETRAIN_COMPRESSOR,
                "proposed_mcsr_checkpoint_is_K_specific": True,
                "full_Z_run_once_and_reused": RUN_FULL_Z_ONCE,
            },
            "aggregate": aggregate,
        },
        final_json,
    )

    write_summary_csv(aggregate, final_csv)
    print_table(aggregate)

    print("\nSaved:")
    print("  JSON:", final_json)
    print("  CSV :", final_csv)
    print("\nCompare CausalSplit-VQA against Random, Grounding, and Generic Bottleneck at EACH K.")
    print("Inspect BOTH validation and test accuracy to quantify the VQA-RAD validation-test gap.")


if __name__ == "__main__":
    main()
