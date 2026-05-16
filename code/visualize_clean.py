import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os

RESULTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/results"
PLOTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/plots"

# full imagenet class names
import urllib.request
# download imagenet labels
labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
urllib.request.urlretrieve(labels_url, "/tmp/imagenet_labels.json")
import json as _json
IMAGENET_LABELS = _json.load(open("/tmp/imagenet_labels.json"))

def get_name(idx):
    try:
        return IMAGENET_LABELS[idx]
    except:
        return f"class_{idx}"

def plot_attack_story(dataset="imagenette", model="vit_base_patch16_224", 
                      attack="hopskipjump", n_images=4):
    """For each image show: Original | Adversarial | Perturbation (amplified)
       With labels showing what the model thinks"""
    
    results_file = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/results.json"
    images_dir = f"{RESULTS_DIR}/{model}/{dataset}/{attack}/images"
    
    if not os.path.exists(results_file):
        print(f"No results for {attack}/{dataset}/{model}")
        return

    data = json.load(open(results_file))
    successful = [r for r in data["per_image"] if r["success"]][:n_images]

    fig, axes = plt.subplots(n_images, 3, figsize=(12, 4*n_images))
    fig.suptitle(f"{attack.upper()} Attack — {dataset} | {model.replace('vit_','').replace('_patch16_224','')}",
                 fontsize=14, fontweight='bold')

    col_titles = ["Original Image", "Adversarial Image", "Perturbation (amplified 10x)"]
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)

    for row, result in enumerate(successful):
        img_id = result["image_id"]
        true_label = result["true_label"]
        adv_pred = result["adv_pred"]
        linf = result["linf"]
        queries = result["queries"]

        orig_path = f"{images_dir}/img_{img_id}_original.npy"
        adv_path = f"{images_dir}/img_{img_id}_adv.npy"

        if not os.path.exists(orig_path):
            continue

        orig = np.load(orig_path)[0].transpose(1, 2, 0)
        adv = np.load(adv_path)[0].transpose(1, 2, 0)
        orig = np.clip(orig, 0, 1)
        adv = np.clip(adv, 0, 1)

        diff = adv - orig
        diff_amp = np.clip(diff * 10 + 0.5, 0, 1)  # amplify 10x, center at 0.5

        # original
        axes[row, 0].imshow(orig)
        axes[row, 0].set_xlabel(f'✓ Model says: "{get_name(true_label)}"',
                                fontsize=10, color='green', fontweight='bold')
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        # adversarial
        axes[row, 1].imshow(adv)
        axes[row, 1].set_xlabel(f'✗ Model says: "{get_name(adv_pred)}"',
                                fontsize=10, color='red', fontweight='bold')
        axes[row, 1].set_xticks([])
        axes[row, 1].set_yticks([])

        # perturbation
        axes[row, 2].imshow(diff_amp)
        axes[row, 2].set_xlabel(f'L-inf={linf:.4f} | Queries={queries}',
                                fontsize=10, color='blue')
        axes[row, 2].set_xticks([])
        axes[row, 2].set_yticks([])

    plt.tight_layout()
    out = f"{PLOTS_DIR}/story_{attack}_{dataset}_{model.replace('vit_','').replace('_patch16_224','')}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)
    attacks = ["pgd", "hopskipjump", "boundary", "signopt"]
    datasets = ["imagenette", "imagewoof"]
    models = ["vit_base_patch16_224", "vit_small_patch16_224"]

    for attack in attacks:
        for dataset in datasets:
            for model in models:
                plot_attack_story(dataset=dataset, model=model,
                                 attack=attack, n_images=4)
    print("Done!")
