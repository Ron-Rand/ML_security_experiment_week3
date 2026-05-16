import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

RESULTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/results"
PLOTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def load_all_results():
    rows = []
    for f in glob.glob(f"{RESULTS_DIR}/*/*/*/*results.json"):
        parts = f.replace(RESULTS_DIR+"/", "").split("/")
        model, dataset, attack = parts[0], parts[1], parts[2]
        with open(f) as fp:
            data = json.load(fp)
        for r in data["per_image"]:
            r["model"] = model
            r["dataset"] = dataset
            r["attack"] = attack
            rows.append(r)
    return rows

def print_summary_table(rows):
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in rows:
        key = (r["attack"], r["dataset"], r["model"])
        grouped[key].append(r)

    print(f"\n{'Attack':<15} {'Dataset':<12} {'Model':<25} {'N':>4} {'Success':>8} {'Queries':>10} {'L-inf':>8} {'L2':>8} {'Time':>8}")
    print("-" * 100)
    for (attack, dataset, model), results in sorted(grouped.items()):
        n = len(results)
        success = np.mean([r["success"] for r in results]) * 100
        queries = np.mean([r["queries"] for r in results])
        linf = np.mean([r["linf"] for r in results])
        l2 = np.mean([r["l2"] for r in results])
        time = np.mean([r["time"] for r in results])
        model_short = model.replace("vit_", "").replace("_patch16_224", "")
        print(f"{attack:<15} {dataset:<12} {model_short:<25} {n:>4} {success:>7.1f}% {queries:>10.0f} {linf:>8.4f} {l2:>8.3f} {time:>7.1f}s")

def plot_success_rate(rows):
    from collections import defaultdict
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]
    datasets = ["imagenette", "imagewoof"]
    models = ["vit_base_patch16_224", "vit_small_patch16_224"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, dataset in zip(axes, datasets):
        for model in models:
            success_rates = []
            for attack in attacks:
                matching = [r for r in rows
                           if r["attack"] == attack
                           and r["dataset"] == dataset
                           and r["model"] == model]
                if matching:
                    success_rates.append(np.mean([r["success"] for r in matching]) * 100)
                else:
                    success_rates.append(0)
            label = "ViT-Base" if "base" in model else "ViT-Small"
            ax.bar([a + ("" if "base" in model else " ") for a in attacks],
                   success_rates, label=label, alpha=0.7)
        ax.set_title(f"Success Rate — {dataset}")
        ax.set_ylabel("Attack Success Rate (%)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/success_rate.png", dpi=150)
    print(f"Saved {PLOTS_DIR}/success_rate.png")

def plot_queries(rows):
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]
    datasets = ["imagenette", "imagewoof"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, dataset in zip(axes, datasets):
        avg_queries = []
        for attack in attacks:
            matching = [r for r in rows
                       if r["attack"] == attack and r["dataset"] == dataset]
            if matching:
                avg_queries.append(np.mean([r["queries"] for r in matching]))
            else:
                avg_queries.append(0)
        bars = ax.bar(attacks, avg_queries, color=["blue","orange","green","red"], alpha=0.7)
        ax.set_title(f"Avg Query Count — {dataset}")
        ax.set_ylabel("Queries per Image")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, avg_queries):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f"{val:.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/query_count.png", dpi=150)
    print(f"Saved {PLOTS_DIR}/query_count.png")

def plot_perturbation(rows):
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]
    datasets = ["imagenette", "imagewoof"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, dataset in zip(axes, datasets):
        avg_linf = []
        for attack in attacks:
            matching = [r for r in rows
                       if r["attack"] == attack and r["dataset"] == dataset]
            if matching:
                avg_linf.append(np.mean([r["linf"] for r in matching]))
            else:
                avg_linf.append(0)
        ax.bar(attacks, avg_linf, color=["blue","orange","green","red"], alpha=0.7)
        ax.axhline(y=0.05, color="red", linestyle="--", label="eps budget (0.05)")
        ax.set_title(f"Avg L-inf Perturbation — {dataset}")
        ax.set_ylabel("L-inf Perturbation")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/perturbation.png", dpi=150)
    print(f"Saved {PLOTS_DIR}/perturbation.png")

def plot_example_images(rows):
    """Show original vs adversarial examples for each attack"""
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]
    dataset = "imagenette"
    model = "vit_base_patch16_224"

    fig, axes = plt.subplots(3, len(attacks), figsize=(16, 10))
    fig.suptitle("Adversarial Examples per Attack (ImageNette, ViT-Base)", fontsize=14)

    for col, attack in enumerate(attacks):
        img_dir = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/images"
        if not os.path.exists(img_dir):
            continue

        # find first successful attack
        matching = [r for r in rows
                   if r["attack"] == attack
                   and r["dataset"] == dataset
                   and r["model"] == model
                   and r["success"]]
        if not matching:
            continue

        img_id = matching[0]["image_id"]
        orig_path = f"{img_dir}/img_{img_id}_original.npy"
        adv_path = f"{img_dir}/img_{img_id}_adv.npy"

        if not os.path.exists(orig_path):
            continue

        orig = np.load(orig_path)[0].transpose(1, 2, 0)
        adv = np.load(adv_path)[0].transpose(1, 2, 0)
        diff = np.abs(adv - orig)
        diff_amplified = diff / diff.max()

        axes[0, col].imshow(np.clip(orig, 0, 1))
        axes[0, col].set_title(f"{attack}\nOriginal")
        axes[0, col].axis("off")

        axes[1, col].imshow(np.clip(adv, 0, 1))
        axes[1, col].set_title(f"Adversarial\n{matching[0]['adv_pred']}")
        axes[1, col].axis("off")

        axes[2, col].imshow(diff_amplified)
        axes[2, col].set_title(f"Perturbation\nL-inf={matching[0]['linf']:.4f}")
        axes[2, col].axis("off")

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/example_images.png", dpi=150)
    print(f"Saved {PLOTS_DIR}/example_images.png")

if __name__ == "__main__":
    print("Loading results...")
    rows = load_all_results()
    print(f"Loaded {len(rows)} total image results")

    if not rows:
        print("No results found yet!")
        exit()

    print_summary_table(rows)
    plot_success_rate(rows)
    plot_queries(rows)
    plot_perturbation(rows)
    plot_example_images(rows)
    print(f"\nAll plots saved to {PLOTS_DIR}")
