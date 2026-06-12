import os
import json
import random
import argparse
from typing import Dict, List
from forbidden_rules import validate_config


BASE_DIR = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai"
OUT_DIR = os.path.join(BASE_DIR, "results", "generated_architectures")
os.makedirs(OUT_DIR, exist_ok=True)


FILTER_CHOICES = [16, 24, 32, 40, 48, 64, 80, 96, 112, 128]
KERNEL_CHOICES = [3, 5, 7]
POOL_CHOICES = ["max", "avg"]
ACT_CHOICES = ["relu", "gelu"]


def make_conv_block(in_filters: int) -> Dict:
    out_filters = random.choice([f for f in FILTER_CHOICES if f >= in_filters][:5] or FILTER_CHOICES[:5])
    return {
        "op": "conv_block",
        "filters": out_filters,
        "kernel_size": random.choice(KERNEL_CHOICES),
        "activation": random.choice(ACT_CHOICES),
        "batch_norm": True,
        "dropout": round(random.choice([0.0, 0.1, 0.15, 0.2, 0.25, 0.3]), 2),
        "parallel": False,
        "skip_from": None
    }


def generate_one_config(model_id: int, seed: int) -> Dict:
    random.seed(seed + model_id)

    n_stages = random.randint(3, 6)
    blocks: List[Dict] = []
    current_filters = random.choice([16, 24, 32])

    for stage_idx in range(n_stages):
        n_blocks = random.randint(1, 3)
        for _ in range(n_blocks):
            b = make_conv_block(current_filters)
            current_filters = b["filters"]
            blocks.append(b)

        blocks.append({
            "op": "pool",
            "type": random.choice(POOL_CHOICES),
            "size": 2,
            "stride": 2,
            "parallel": False,
            "skip_from": None
        })

    config = {
        "model_name": f"generated_histocnn_{model_id:03d}",
        "seed": seed + model_id,
        "input_shape": [224, 224, 3],
        "num_classes": 1,
        "pretrained": False,
        "weights_path": "",
        "blocks": blocks,
        "head": {
            "type": "plain_binary",
            "global_pool": "gap",
            "dense_units": random.choice([32, 64, 96, 128]),
            "dense_activation": random.choice(ACT_CHOICES),
            "dropout": round(random.choice([0.2, 0.3, 0.4, 0.5]), 2),
            "output_activation": "sigmoid",
            "prototype_mode": False
        }
    }
    return config


def generate_candidates(num_candidates: int, seed: int) -> int:
    saved = 0
    attempts = 0
    target_attempts = num_candidates * 5

    while saved < num_candidates and attempts < target_attempts:
        attempts += 1
        cfg = generate_one_config(model_id=attempts, seed=seed)
        ok, reasons = validate_config(cfg)

        if not ok:
            continue

        out_path = os.path.join(OUT_DIR, f"{cfg['model_name']}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        saved += 1
        print(f"[OK] saved {out_path}")

    print(f"\nGenerated {saved}/{num_candidates} valid configs.")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_candidates", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_candidates(args.num_candidates, args.seed)


if __name__ == "__main__":
    main()