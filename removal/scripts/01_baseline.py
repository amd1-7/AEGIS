"""Baseline : décoder les images marquées SANS attaque et vérifier qu'on retrouve les messages.

Usage :
  python scripts/01_baseline.py --images data/watermarked --messages data/messages.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trustmark_io import load_trustmark, evaluate

SEED = 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="dossier des images marquées")
    p.add_argument("--messages", required=True, help="CSV avec colonnes filename,message")
    p.add_argument("--mode", default="binary", choices=["binary", "text"], help="format des messages")
    p.add_argument("--model-type", default="Q")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    np.random.seed(SEED); torch.manual_seed(SEED)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    msgs = pd.read_csv(a.messages, dtype=str)
    tm = load_trustmark(a.model_type)

    rows = []
    for _, r in tqdm(msgs.iterrows(), total=len(msgs), desc="baseline"):
        path = Path(a.images) / r["filename"]
        if not path.exists():
            print(f"[manquant] {path}"); continue
        res = evaluate(tm, Image.open(path), r["message"], a.mode)
        rows.append({"filename": r["filename"], "message": r["message"], **res})

    df = pd.DataFrame(rows)
    df.to_csv(out / "baseline.csv", index=False)

    print(f"\nImages évaluées      : {len(df)}")
    print(f"Taux de détection    : {df.detected.mean():.1%}")
    print(f"Message exact        : {df.message_ok.mean():.1%}")
    print(f"Bit accuracy moyenne : {df.bit_accuracy.mean():.3f} "
          f"(min {df.bit_accuracy.min():.3f}, médiane {df.bit_accuracy.median():.3f})")
    bad = df[~df.message_ok]
    if len(bad):
        print(f"\n{len(bad)} image(s) anormale(s) :")
        print(bad[["filename", "bit_accuracy", "detected"]].to_string(index=False))

    plt.hist(df.bit_accuracy, bins=20, range=(0, 1))
    plt.axvline(0.5, ls="--", c="grey", label="hasard (0.5)")
    plt.xlabel("bit accuracy (100 bits bruts)"); plt.ylabel("nb d'images")
    plt.title("Baseline : images marquées, sans attaque"); plt.legend()
    plt.savefig(out / "baseline_hist.png", dpi=120, bbox_inches="tight")
    print(f"\n-> {out/'baseline.csv'} et {out/'baseline_hist.png'}")


if __name__ == "__main__":
    main()
