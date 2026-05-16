import os
import sys
import json
import numpy as np
from models import get_model, MODELS
from datasets import get_dataset, DATASETS
from attacks import get_art_classifier, get_attack, ATTACKS
from evaluate import evaluate_attack_incremental, summarize

RESULTS_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/results"
N_ATTACKED = int(os.environ.get("N_ATTACKED", 100))  # target attacked images
EPS = 0.05

CONFIGS = []
for model_name in MODELS:
    for dataset_name in DATASETS:
        for attack_name in ATTACKS:
            CONFIGS.append((model_name, dataset_name, attack_name))

def run_job(job_id):
    model_name, dataset_name, attack_name = CONFIGS[job_id]
    print(f"\n{'='*60}")
    print(f"Job {job_id}: {attack_name} | {dataset_name} | {model_name}")
    print(f"N_ATTACKED={N_ATTACKED}, EPS={EPS}")
    print(f"{'='*60}")

    job_dir = f"{RESULTS_DIR}/{model_name}/{dataset_name}/{attack_name}"
    results_file = f"{job_dir}/results.json"
    images_dir = f"{job_dir}/images"
    os.makedirs(job_dir, exist_ok=True)

    if os.path.exists(results_file):
        with open(results_file) as f:
            existing = json.load(f)
        already_done = {r["image_id"] for r in existing["per_image"]}
        results = existing["per_image"]
        print(f"Resuming from {len(results)} already completed images")
    else:
        already_done = set()
        results = []

    # check if we already have enough
    if len(results) >= N_ATTACKED:
        print(f"Already have {len(results)} attacked images, done!")
        return

    model = get_model(model_name)
    # load full dataset — we'll stop when we have enough
    loader, n_classes, label_map = get_dataset(dataset_name, n_samples=500)
    classifier = get_art_classifier(model, n_classes=1000)
    attack = get_attack(attack_name, classifier, eps=EPS)

    print(f"Running {attack_name}, targeting {N_ATTACKED} attacked images...")
    new_results = evaluate_attack_incremental(
        classifier=classifier,
        attack=attack,
        dataloader=loader,
        label_map=label_map,
        attack_name=attack_name,
        already_done=already_done,
        results=results,
        results_file=results_file,
        save_dir=images_dir,
        target_count=N_ATTACKED,
    )

    summary = summarize(new_results, attack_name, dataset_name, model_name)
    output = {"summary": summary, "per_image": new_results}
    with open(results_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Saved to {results_file}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_experiment.py <job_id>")
        print(f"Total jobs: {len(CONFIGS)}")
        for i, (m, d, a) in enumerate(CONFIGS):
            print(f"  {i}: {a} | {d} | {m}")
        sys.exit(1)

    job_id = int(sys.argv[1])
    print(f"Total configs: {len(CONFIGS)}")
    run_job(job_id)
