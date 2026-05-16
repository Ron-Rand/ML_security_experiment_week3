import numpy as np
import time
import json
import os

class QueryCounter:
    def __init__(self, classifier):
        self.classifier = classifier
        self.count = 0
        self._original_predict = classifier.predict
        outer = self

        def counting_predict(x, **kwargs):
            outer.count += len(x)
            return outer._original_predict(x, **kwargs)

        classifier.predict = counting_predict

    def reset(self):
        self.count = 0


def evaluate_attack_incremental(classifier, attack, dataloader, label_map,
                                 attack_name, already_done, results,
                                 results_file, save_dir=None, target_count=100):
    query_counter = QueryCounter(classifier)
    is_whitebox = attack_name == "pgd"

    for i, (x, y) in enumerate(dataloader):
        # stop if we have enough attacked images
        if len(results) >= target_count:
            print(f"  Reached target of {target_count} attacked images, stopping.")
            break

        if i in already_done:
            continue

        x_np = x.numpy().astype(np.float32)
        true_imagenet = label_map[y.item()]

        query_counter.reset()
        clean_pred = np.argmax(classifier.predict(x_np), axis=1)[0]
        if clean_pred != true_imagenet:
            already_done.add(i)
            continue

        query_counter.reset()
        start = time.time()
        x_adv = attack.generate(x=x_np)
        elapsed = time.time() - start

        adv_pred = np.argmax(classifier.predict(x_adv), axis=1)[0]
        success = bool(adv_pred != true_imagenet)

        diff = x_adv - x_np
        linf = float(np.max(np.abs(diff)))
        l2 = float(np.sqrt(np.sum(diff ** 2)))
        queries = attack.max_iter if is_whitebox else query_counter.count

        result = {
            "image_id": i,
            "true_label": int(true_imagenet),
            "clean_pred": int(clean_pred),
            "adv_pred": int(adv_pred),
            "success": success,
            "linf": linf,
            "l2": l2,
            "time": elapsed,
            "queries": queries,
        }
        results.append(result)
        already_done.add(i)

        print(f"  [{len(results)}/{target_count}] img={i}, success={success}, "
              f"linf={linf:.4f}, queries={queries}, time={elapsed:.1f}s")

        output = {"summary": {}, "per_image": results}
        with open(results_file, "w") as f:
            json.dump(output, f, indent=2)

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            np.save(f"{save_dir}/img_{i}_original.npy", x_np)
            np.save(f"{save_dir}/img_{i}_adv.npy", x_adv)

    return results


def summarize(results, attack_name, dataset_name, model_name):
    if not results:
        return {}

    successes = [r["success"] for r in results]
    queries = [r["queries"] for r in results]
    linfs = [r["linf"] for r in results]
    l2s = [r["l2"] for r in results]
    times = [r["time"] for r in results]

    summary = {
        "attack": attack_name,
        "dataset": dataset_name,
        "model": model_name,
        "n_images": len(results),
        "success_rate": float(np.mean(successes)),
        "avg_queries": float(np.mean(queries)),
        "avg_linf": float(np.mean(linfs)),
        "avg_l2": float(np.mean(l2s)),
        "avg_time": float(np.mean(times)),
    }

    print(f"\n=== Summary: {attack_name} | {dataset_name} | {model_name} ===")
    print(f"  Success rate:  {summary['success_rate']*100:.1f}%")
    print(f"  Avg queries:   {summary['avg_queries']:.0f}")
    print(f"  Avg L-inf:     {summary['avg_linf']:.4f}")
    print(f"  Avg L2:        {summary['avg_l2']:.3f}")
    print(f"  Avg time:      {summary['avg_time']:.1f}s")

    return summary
