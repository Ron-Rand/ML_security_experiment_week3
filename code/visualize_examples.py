import numpy as np
import matplotlib.pyplot as plt
import json
import os
import glob

RESULTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/results"
PLOTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/plots"

# ImageNet class names for common indices
IMAGENET_NAMES = {
    0: "tench", 217: "english springer", 482: "cassette player",
    491: "chain saw", 497: "church", 566: "french horn",
    569: "garbage truck", 571: "gas pump", 574: "golf ball",
    701: "parachute", 155: "shih-tzu", 159: "rhodesian ridgeback",
    162: "beagle", 167: "english foxhound", 176: "border terrier",
    185: "australian terrier", 207: "golden retriever", 229: "old english sheepdog",
    248: "samoyed", 273: "dingo"
}

def get_name(idx):
    return IMAGENET_NAMES.get(idx, f"class_{idx}")

def plot_interesting_examples(dataset="imagenette", model="vit_base_patch16_224", n=4):
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]

    # find interesting examples — ones where all 4 attacks succeeded on same image
    pgd_file = f"{RESULTS_DIR}/{model}/{dataset}/pgd/results.json"
    pgd_data = json.load(open(pgd_file))
    pgd_ids = {r["image_id"]: r for r in pgd_data["per_image"] if r["success"]}

    # pick n interesting images
    selected_ids = list(pgd_ids.keys())[:n]

    fig, axes = plt.subplots(len(selected_ids), len(attacks)+1,
                             figsize=(4*(len(attacks)+1), 4*len(selected_ids)))
    fig.suptitle(f"Adversarial Examples — {dataset} | {model.replace('vit_','').replace('_patch16_224','')}",
                 fontsize=14, y=1.02)

    for row, img_id in enumerate(selected_ids):
        # load original
        orig_path = f"{RESULTS_DIR}/{model}/{dataset}/pgd/images/img_{img_id}_original.npy"
        if not os.path.exists(orig_path):
            continue
        orig = np.load(orig_path)[0].transpose(1, 2, 0)
        orig = np.clip(orig, 0, 1)

        true_label = pgd_ids[img_id]["true_label"]

        # show original
        axes[row, 0].imshow(orig)
        axes[row, 0].set_title(f"Original\n'{get_name(true_label)}'", fontsize=9)
        axes[row, 0].axis("off")

        # show each attack
        for col, attack in enumerate(attacks):
            adv_path = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/images/img_{img_id}_adv.npy"
            result_file = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/results.json"

            if not os.path.exists(adv_path):
                axes[row, col+1].axis("off")
                continue

            adv = np.load(adv_path)[0].transpose(1, 2, 0)
            adv = np.clip(adv, 0, 1)

            # get prediction
            data = json.load(open(result_file))
            result = next((r for r in data["per_image"] if r["image_id"] == img_id), None)

            if result:
                adv_pred = result["adv_pred"]
                linf = result["linf"]
                title = f"{attack}\n→'{get_name(adv_pred)}'\nL-inf={linf:.3f}"
            else:
                title = attack

            axes[row, col+1].imshow(adv)
            axes[row, col+1].set_title(title, fontsize=9)
            axes[row, col+1].axis("off")

    plt.tight_layout()
    out = f"{PLOTS_DIR}/examples_{dataset}_{model.replace('vit_','').replace('_patch16_224','')}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()

def plot_perturbation_comparison(dataset="imagenette", model="vit_base_patch16_224", n=3):
    """Show original, adversarial, and amplified perturbation side by side"""
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]

    pgd_file = f"{RESULTS_DIR}/{model}/{dataset}/pgd/results.json"
    pgd_data = json.load(open(pgd_file))
    selected = [r for r in pgd_data["per_image"] if r["success"]][:n]

    fig, axes = plt.subplots(n, len(attacks)*2,
                             figsize=(4*len(attacks)*2, 4*n))
    fig.suptitle(f"Adversarial vs Perturbation — {dataset}", fontsize=14)

    for row, pgd_result in enumerate(selected):
        img_id = pgd_result["image_id"]
        orig_path = f"{RESULTS_DIR}/{model}/{dataset}/pgd/images/img_{img_id}_original.npy"
        if not os.path.exists(orig_path):
            continue
        orig = np.load(orig_path)[0].transpose(1, 2, 0)
        orig = np.clip(orig, 0, 1)

        for col, attack in enumerate(attacks):
            adv_path = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/images/img_{img_id}_adv.npy"
            if not os.path.exists(adv_path):
                axes[row, col*2].axis("off")
                axes[row, col*2+1].axis("off")
                continue

            adv = np.load(adv_path)[0].transpose(1, 2, 0)
            adv = np.clip(adv, 0, 1)
            diff = np.abs(adv - orig)
            diff_amp = diff / (diff.max() + 1e-8)

            axes[row, col*2].imshow(adv)
            axes[row, col*2].set_title(f"{attack}\nadversarial", fontsize=8)
            axes[row, col*2].axis("off")

            axes[row, col*2+1].imshow(diff_amp)
            axes[row, col*2+1].set_title(f"perturbation\n(amplified)", fontsize=8)
            axes[row, col*2+1].axis("off")

    plt.tight_layout()
    out = f"{PLOTS_DIR}/perturbation_comparison_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    for dataset in ["imagenette", "imagewoof"]:
        for model in ["vit_base_patch16_224", "vit_small_patch16_224"]:
            print(f"Generating examples for {dataset} | {model}...")
            plot_interesting_examples(dataset=dataset, model=model, n=4)
            plot_perturbation_comparison(dataset=dataset, model=model, n=3)

    print("Done!")
