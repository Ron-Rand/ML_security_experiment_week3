import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/results"
PLOTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

models = ["vit_base_patch16_224", "vit_small_patch16_224"]
datasets = ["imagenette", "imagewoof"]
attacks = ["pgd", "hopskipjump", "boundary", "signopt"]

def load_common_results():
    """Load only images that all 4 attacks processed for fair comparison"""
    all_data = {}
    for model in models:
        for dataset in datasets:
            sets = []
            for attack in attacks:
                f = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/results.json"
                d = json.load(open(f))
                ids = {r["image_id"] for r in d["per_image"]}
                sets.append(ids)
            common = sets[0] & sets[1] & sets[2] & sets[3]

            for attack in attacks:
                f = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/results.json"
                d = json.load(open(f))
                filtered = [r for r in d["per_image"] if r["image_id"] in common]
                key = (attack, dataset, model)
                all_data[key] = filtered

    return all_data

def print_summary_table(all_data):
    print(f"\n{'Attack':<15} {'Dataset':<12} {'Model':<8} {'N':>4} {'Success':>8} {'Queries':>10} {'L-inf':>8} {'L2':>8} {'Time':>8}")
    print("-" * 85)
    for model in models:
        for dataset in datasets:
            for attack in attacks:
                results = all_data[(attack, dataset, model)]
                n = len(results)
                if n == 0:
                    continue
                success = np.mean([r["success"] for r in results]) * 100
                queries = np.mean([r["queries"] for r in results])
                linf = np.mean([r["linf"] for r in results])
                l2 = np.mean([r["l2"] for r in results])
                time = np.mean([r["time"] for r in results])
                m = "base" if "base" in model else "small"
                print(f"{attack:<15} {dataset:<12} {m:<8} {n:>4} {success:>7.1f}% {queries:>10.0f} {linf:>8.4f} {l2:>8.3f} {time:>7.1f}s")
        print()

def plot_success_rate(all_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Attack Success Rate (Common Images Only)", fontsize=14, fontweight='bold')

    for row, model in enumerate(models):
        for col, dataset in enumerate(datasets):
            ax = axes[row, col]
            x = np.arange(len(attacks))
            model_short = "ViT-Base" if "base" in model else "ViT-Small"

            success_rates = []
            for attack in attacks:
                results = all_data[(attack, dataset, model)]
                success_rates.append(np.mean([r["success"] for r in results]) * 100 if results else 0)

            bars = ax.bar(x, success_rates, color=["blue","orange","green","red"], alpha=0.7)
            ax.set_title(f"{model_short} — {dataset}")
            ax.set_xticks(x)
            ax.set_xticklabels(attacks)
            ax.set_ylabel("Success Rate (%)")
            ax.set_ylim(0, 110)
            ax.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, success_rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f"{val:.0f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/success_rate2.png", dpi=150)
    print(f"Saved success_rate2.png")
    plt.close()

def plot_queries(all_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Avg Query Count (Common Images Only)", fontsize=14, fontweight='bold')

    for row, model in enumerate(models):
        for col, dataset in enumerate(datasets):
            ax = axes[row, col]
            model_short = "ViT-Base" if "base" in model else "ViT-Small"

            avg_queries = []
            for attack in attacks:
                results = all_data[(attack, dataset, model)]
                avg_queries.append(np.mean([r["queries"] for r in results]) if results else 0)

            bars = ax.bar(attacks, avg_queries, color=["blue","orange","green","red"], alpha=0.7)
            ax.set_title(f"{model_short} — {dataset}")
            ax.set_ylabel("Queries per Image")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, avg_queries):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                           f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/query_count2.png", dpi=150)
    print(f"Saved query_count2.png")
    plt.close()

def plot_perturbation(all_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Avg L-inf Perturbation (Common Images Only)", fontsize=14, fontweight='bold')

    for row, model in enumerate(models):
        for col, dataset in enumerate(datasets):
            ax = axes[row, col]
            model_short = "ViT-Base" if "base" in model else "ViT-Small"

            avg_linf = []
            for attack in attacks:
                results = all_data[(attack, dataset, model)]
                avg_linf.append(np.mean([r["linf"] for r in results]) if results else 0)

            bars = ax.bar(attacks, avg_linf, color=["blue","orange","green","red"], alpha=0.7)
            ax.axhline(y=0.05, color="red", linestyle="--", label="eps budget (0.05)")
            ax.set_title(f"{model_short} — {dataset}")
            ax.set_ylabel("L-inf Perturbation")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, avg_linf):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/perturbation2.png", dpi=150)
    print(f"Saved perturbation2.png")
    plt.close()

def plot_time(all_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Avg Time per Image (Common Images Only)", fontsize=14, fontweight='bold')

    for row, model in enumerate(models):
        for col, dataset in enumerate(datasets):
            ax = axes[row, col]
            model_short = "ViT-Base" if "base" in model else "ViT-Small"

            avg_time = []
            for attack in attacks:
                results = all_data[(attack, dataset, model)]
                avg_time.append(np.mean([r["time"] for r in results]) if results else 0)

            bars = ax.bar(attacks, avg_time, color=["blue","orange","green","red"], alpha=0.7)
            ax.set_title(f"{model_short} — {dataset}")
            ax.set_ylabel("Time (seconds)")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, avg_time):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f"{val:.0f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/time2.png", dpi=150)
    print(f"Saved time2.png")
    plt.close()

if __name__ == "__main__":
    print("Loading common results...")
    all_data = load_common_results()
    total = sum(len(v) for v in all_data.values())
    print(f"Loaded {total} total results (common images only)")

    print_summary_table(all_data)
    plot_success_rate(all_data)
    plot_queries(all_data)
    plot_perturbation(all_data)
    plot_time(all_data)
    print(f"\nAll plots saved to {PLOTS_DIR}")
