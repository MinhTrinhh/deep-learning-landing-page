"""M3 evaluation: improved (gated) fusion vs. the M2 baselines, ablations, missing modality, gate analysis.

  python code/evaluate_m3.py --runs RUNS_DIR --features FEAT_DIR --out outputs/metrics/m3 \\
                             --checkpoints checkpoints --data DATA_DIR

Model selection uses validation macro-F1 only:
  text / image / concat  best run of that kind (as in M2)
  late fusion            no training: alpha * log p_text + (1 - alpha) * log p_image of the selected
                         unimodal heads, alpha chosen on val per seed
  improved               best gated run (grid over aux-loss weight and modality dropout)

Writes to --out:
  results_all.csv/.md       every run, mean ± std over seeds (+ late fusion)
  main_results.md           the five compared models with cost columns
  grid.md                   gated grid: aux weight x modality dropout
  ablation.md               one factor changed at a time from the improved model
  missing_modality.csv/.md  test macro-F1 with the image or the text removed
  modality_agreement.csv    text / image / improved correctness per seed (support vs. conflict)
  improved_vs_concat.csv    articles fixed / broken by the improved model relative to concat
  fusion_cases.csv          support / harm articles of the best improved seed (+ headline, gate value)
  gate.csv                  mean text weight of the gate by outcome group and by class
  per_class_f1.csv
  figures/                  model_comparison, ablation, missing_modality, gate, per_class_delta,
                            learning_curves_improved, confusion_improved
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import load_runs, plot_confusion
from models import MLPHead
from plot_m2 import GAIN, GRID, INK, LOSS, MUTED, save

ORDER = ["text", "image", "concat", "late", "improved"]
LABEL = {"text": "Text only (RoBERTa)", "image": "Image only (ViT)", "concat": "Concat fusion (M2)",
         "late": "Late fusion (prob. average)", "improved": "Gated fusion + aux + mod. dropout"}
COLOR = {"text": "#2a78d6", "image": "#eb6834", "concat": "#1baf7a", "late": "#8b6fd1", "improved": "#d4a20b"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/metrics/m3"))
    p.add_argument("--checkpoints", type=Path, default=None)
    p.add_argument("--data", type=Path, default=None, help="N24News folder, adds headlines to fusion_cases.csv")
    return p.parse_args()


def pm(values, scale=100):
    values = np.asarray(values, dtype=float) * scale
    return f"{values.mean():.2f} ± {values.std(ddof=1) if len(values) > 1 else 0:.2f}"


def scores(y, pred, n):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=range(n), zero_division=0))}


# ---------------------------------------------------------------- tables
def run_table(runs):
    rows = []
    for m in runs:
        hp = m["hyperparameters"]
        miss = m.get("test_missing_modality") or {}
        rows.append({
            "model": m["model"], "run": m["run"], "seed": m["seed"], "parameters": m["parameters"],
            "aux_weight": hp.get("aux_weight", 0.0), "modality_dropout": hp.get("modality_dropout", 0.0),
            "val_macro_f1": m["val"]["macro_f1"], "test_accuracy": m["test"]["accuracy"],
            "test_macro_f1": m["test"]["macro_f1"], "best_epoch": m["best_epoch"],
            "train_seconds": m["train_seconds"], "test_inference_seconds": m.get("test_inference_seconds", np.nan),
            "text_only_macro_f1": miss.get("text_only", {}).get("macro_f1", np.nan),
            "image_only_macro_f1": miss.get("image_only", {}).get("macro_f1", np.nan),
        })
    return pd.DataFrame(rows)


def summarize(per_seed):
    keys = ["model", "run", "aux_weight", "modality_dropout"]
    metrics = ["val_macro_f1", "test_accuracy", "test_macro_f1", "train_seconds", "test_inference_seconds",
               "text_only_macro_f1", "image_only_macro_f1", "best_epoch"]
    return per_seed.groupby(keys, dropna=False).agg(
        seeds=("seed", "nunique"), parameters=("parameters", "first"),
        **{c: (c, "mean") for c in metrics}, **{f"{c}_std": (c, "std") for c in metrics},
    ).reset_index().sort_values("val_macro_f1", ascending=False)


def fmt(r, col, scale=100):
    if pd.isna(r[col]):
        return "–"
    return f"{scale * r[col]:.2f} ± {scale * (0 if pd.isna(r[col + '_std']) else r[col + '_std']):.2f}"


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


# ---------------------------------------------------------------- late fusion
def load_features(features_dir, names):
    index = pd.read_csv(features_dir / "index.csv", dtype={"image_id": str})
    return index, {n: torch.from_numpy(np.load(features_dir / f"{n}.npy").astype(np.float32)) for n in names}


@torch.no_grad()
def head_log_probs(run, feats, rows):
    ckpt = torch.load(run["dir"] / "model.pt", map_location="cpu")
    model = MLPHead(ckpt["input_dims"], ckpt["num_classes"], ckpt["hidden"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    feat = run["text_feat"] or run["image_feat"]
    return torch.log_softmax(model(feats[feat][rows]), 1).numpy()


def late_fusion(text_runs, image_runs, features_dir):
    names = {text_runs[0]["text_feat"], image_runs[0]["image_feat"]}
    index, feats = load_features(features_dir, names)
    split, y = index["split"].to_numpy(), index["y"].to_numpy()
    val_rows, test_rows = np.flatnonzero(split == "val"), np.flatnonzero(split == "test")
    n = len(text_runs[0]["classes"])
    out = []
    for t in text_runs:
        i = next((r for r in image_runs if r["seed"] == t["seed"]), None)
        if i is None:
            continue
        lv = [head_log_probs(r, feats, val_rows) for r in (t, i)]
        lt = [head_log_probs(r, feats, test_rows) for r in (t, i)]
        grid = np.round(np.arange(0, 1.0001, 0.05), 2)
        val_f1 = [scores(y[val_rows], (a * lv[0] + (1 - a) * lv[1]).argmax(1), n)["macro_f1"] for a in grid]
        alpha = float(grid[int(np.argmax(val_f1))])
        probs = alpha * lt[0] + (1 - alpha) * lt[1]
        test = scores(y[test_rows], probs.argmax(1), n)
        out.append({"model": "late", "run": f"late_{t['run']}+{i['run']}", "seed": t["seed"],
                    "parameters": 0, "aux_weight": 0.0, "modality_dropout": 0.0, "alpha": alpha,
                    "val_macro_f1": max(val_f1), "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"],
                    "best_epoch": np.nan, "train_seconds": 0.0, "test_inference_seconds": np.nan,
                    "text_only_macro_f1": t["test"]["macro_f1"], "image_only_macro_f1": i["test"]["macro_f1"],
                    "test_pred": probs.argmax(1),
                    "test_per_class_f1": dict(zip(t["classes"], f1_score(
                        y[test_rows], probs.argmax(1), average=None, labels=range(n), zero_division=0)))})
    return out


# ---------------------------------------------------------------- agreement / gate
def agreement(groups, labels_by_id, best_seed, classes, headlines=None):
    """groups: kind -> list of runs (text, image, concat, improved)."""
    rows, vs_concat, cases, gate_rows = [], [], None, []
    for seed in sorted(r["seed"] for r in groups["improved"]):
        g = {k: next((r for r in groups[k] if r["seed"] == seed), None) for k in groups}
        if None in g.values():
            continue
        ids = np.load(g["text"]["dir"] / "test_image_ids.npy")
        y = labels_by_id.loc[ids].to_numpy()
        pred = {k: np.load(g[k]["dir"] / "test_probs.npy").argmax(1) for k in g}
        t, i, f, c = (pred[k] == y for k in ("text", "image", "improved", "concat"))
        rows.append({
            "seed": seed, "n_test": len(y), "all correct": int((t & i & f).sum()),
            "support: text wrong, fusion right": int((~t & f).sum()),
            "harm: text right, fusion wrong": int((t & ~f).sum()),
            "conflict: text right, image wrong -> fusion right": int((t & ~i & f).sum()),
            "conflict: text right, image wrong -> fusion wrong": int((t & ~i & ~f).sum()),
            "conflict: image right, text wrong -> fusion right": int((~t & i & f).sum()),
            "conflict: image right, text wrong -> fusion wrong": int((~t & i & ~f).sum()),
            "both unimodal wrong, fusion right": int((~t & ~i & f).sum()),
            "all wrong": int((~t & ~i & ~f).sum()),
        })
        vs_concat.append({"seed": seed, "improved right, concat wrong": int((f & ~c).sum()),
                          "concat right, improved wrong": int((~f & c).sum()),
                          "harm of concat (text right, concat wrong)": int((t & ~c).sum()),
                          "harm of improved (text right, improved wrong)": int((t & ~f).sum())})

        gate = np.load(g["improved"]["dir"] / "test_gate.npy").astype(float)
        groups_mask = {
            "all test articles": np.ones_like(t),
            "text right, image wrong": t & ~i, "image right, text wrong": ~t & i,
            "both right": t & i, "both wrong": ~t & ~i,
            "support (improved fixes text)": ~t & f, "harm (improved breaks text)": t & ~f,
        }
        for name, mask in groups_mask.items():
            gate_rows.append({"seed": seed, "group": name, "n": int(mask.sum()),
                              "mean text weight": float(gate[mask].mean()) if mask.any() else np.nan})
        for k, cls in enumerate(classes):
            mask = y == k
            gate_rows.append({"seed": seed, "group": f"class: {cls}", "n": int(mask.sum()),
                              "mean text weight": float(gate[mask].mean())})

        if seed == best_seed:
            keep = (t != f) | (c != f)
            cases = pd.DataFrame({
                "image_id": ids[keep],
                "case": np.select([~t[keep] & f[keep], t[keep] & ~f[keep]],
                                  ["support (improved fixes text)", "harm (improved breaks text)"],
                                  "differs from concat only"),
                "true": np.asarray(classes)[y[keep]],
                **{f"{k}_pred": np.asarray(classes)[pred[k][keep]] for k in ("text", "image", "concat", "improved")},
                "gate_text_weight": gate[keep].round(3),
            })
            if headlines is not None:
                cases.insert(1, "headline", headlines.loc[cases["image_id"]].to_numpy())
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"seed": "mean", **table.drop(columns="seed").mean().round(1).to_dict()}
    vs = pd.DataFrame(vs_concat)
    vs.loc[len(vs)] = {"seed": "mean", **vs.drop(columns="seed").mean().round(1).to_dict()}
    gate_df = pd.DataFrame(gate_rows).groupby("group", sort=False).agg(
        n=("n", "first"), mean_text_weight=("mean text weight", "mean")).round(4).reset_index()
    return table, vs, cases, gate_df


# ---------------------------------------------------------------- figures
def fig_comparison(main, path):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = range(len(main))[::-1]
    for yi, (kind, r) in zip(y, main.items()):
        v, s = 100 * r["test_macro_f1"], 100 * (r["test_macro_f1_std"] or 0)
        ax.barh(yi, v, height=0.55, color=COLOR[kind])
        ax.errorbar(v, yi, xerr=s, color=INK, capsize=3, linewidth=1)
        ax.text(v + 1.5, yi, f"{v:.2f} ± {s:.2f}", va="center", fontsize=9)
    ax.set_yticks(list(y), [LABEL[k] for k in main])
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set(title="Test macro-F1 (mean ± std over 3 seeds)", xlabel="macro-F1 (%)")
    save(fig, path)


def fig_ablation(rows, path):
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.2))
    y = range(len(rows))[::-1]
    lo = min(100 * r["test_macro_f1"] for _, r in rows) - 2
    for yi, (name, r) in zip(y, rows):
        v, s = 100 * r["test_macro_f1"], 100 * (r["test_macro_f1_std"] or 0)
        ax.barh(yi, v - lo, left=lo, height=0.55, color=COLOR["improved"] if name.startswith("Improved") else MUTED)
        ax.errorbar(v, yi, xerr=s, color=INK, capsize=3, linewidth=1)
        ax.text(v + s + 0.1, yi, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(list(y), [n for n, _ in rows], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set(title="Ablation: test macro-F1 (one factor changed at a time)", xlabel="macro-F1 (%)")
    save(fig, path)


def fig_missing(miss, path):
    conds = [("test_macro_f1", "both modalities"), ("text_only_macro_f1", "image removed"),
             ("image_only_macro_f1", "text removed")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / len(miss)
    for j, (name, r) in enumerate(miss.iterrows()):
        vals = [100 * r[c] for c, _ in conds]
        xs = np.arange(len(conds)) + (j - (len(miss) - 1) / 2) * width
        ax.bar(xs, vals, width=width * 0.95, label=name, color=plt.cm.viridis(j / max(1, len(miss) - 1)))
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(conds)), [c for _, c in conds])
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper right")
    ax.set(title="Missing modality at test time (test macro-F1, mean of 3 seeds)", ylabel="macro-F1 (%)")
    save(fig, path)


def fig_gate(gate_df, path):
    df = gate_df[~gate_df["group"].str.startswith("class:")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = [GAIN if "support" in gname or "text right" in gname else LOSS if "harm" in gname or "image right" in gname
              else MUTED for gname in df["group"]]
    ax.barh(range(len(df)), df["mean_text_weight"], color=colors, height=0.6)
    for k, (v, n) in enumerate(zip(df["mean_text_weight"], df["n"])):
        ax.text(v + 0.01, k, f"{v:.3f}  (n={n})", va="center", fontsize=8)
    ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(df)), df["group"], fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.grid(axis="y", visible=False)
    ax.set(title="Mean gate weight on text (1 = text only, 0 = image only), test set",
           xlabel="mean g over dimensions, averaged over articles and seeds")
    save(fig, path)


def fig_per_class(per_class, path):
    df = per_class.copy() * 100
    df = df.sort_values("text")
    d1, d2 = df["improved"] - df["text"], df["improved"] - df["concat"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    for ax, d, title in ((axes[0], d1, "Improved minus text"), (axes[1], d2, "Improved minus concat")):
        ax.barh(range(len(df)), d, height=0.6, color=[GAIN if v > 0 else LOSS for v in d])
        for k, v in enumerate(d):
            ax.text(v + (0.1 if v >= 0 else -0.1), k, f"{v:+.1f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color=MUTED, linewidth=1)
        lim = max(abs(d).max() * 1.4, 1)
        ax.set_xlim(-lim, lim)
        ax.set(title=f"{title} (test F1 points)", xlabel="Δ F1")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(df)), df.index)
    save(fig, path)


def fig_curves(runs, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for r in runs:
        h = pd.read_csv(r["dir"] / "history.csv")
        a.plot(h["epoch"], 100 * h["val_macro_f1"], color=COLOR["improved"], alpha=0.8)
        a.plot(r["best_epoch"], 100 * h["val_macro_f1"].iloc[r["best_epoch"] - 1], "o", color=INK, markersize=4)
        b.plot(h["epoch"], h["train_loss"], "--", color=COLOR["improved"], alpha=0.8)
        b.plot(h["epoch"], h["val_loss"], color=COLOR["improved"], alpha=0.8)
    a.set(title="Improved model: val macro-F1 per seed (dot = best)", xlabel="epoch", ylabel="macro-F1 (%)")
    b.set(title="Train loss incl. aux terms (dashed) / val fusion CE (solid)", xlabel="epoch", ylabel="loss")
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    per_seed = run_table(runs)
    summary = summarize(per_seed)

    best_run = {k: summary[summary["model"] == k]["run"].iloc[0] for k in ("text", "image", "concat", "gated")
                if (summary["model"] == k).any()}
    if "gated" not in best_run:
        raise SystemExit("no gated runs found: train the improved model first")
    groups = {k: [m for m in runs if m["run"] == best_run[k]] for k in ("text", "image", "concat")}
    groups["improved"] = [m for m in runs if m["run"] == best_run["gated"]]

    late = late_fusion(groups["text"], groups["image"], args.features)
    late_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("test_pred", "test_per_class_f1")} for r in late])
    summary = pd.concat([summary, summarize(late_df)]).sort_values("val_macro_f1", ascending=False)
    summary.round(5).to_csv(out / "results_all.csv", index=False)

    row = {k: summary[summary["run"] == best_run[k]].iloc[0] for k in ("text", "image", "concat")}
    row["late"] = summary[summary["model"] == "late"].iloc[0]
    row["improved"] = summary[summary["run"] == best_run["gated"]].iloc[0]
    imp = row["improved"]
    lam, p = imp["aux_weight"], imp["modality_dropout"]

    # all runs
    lines = [[r["model"], f"`{r['run']}`", r["seeds"], fmt(r, "val_macro_f1"), fmt(r, "test_accuracy"),
              fmt(r, "test_macro_f1"), f"{int(r['parameters']):,}"] for _, r in summary.iterrows()]
    (out / "results_all.md").write_text(md_table(
        ["Kind", "Run", "Seeds", "Val macro-F1", "Test acc.", "Test macro-F1", "Head params"], lines), encoding="utf-8")

    # main table
    lines = []
    for k in ORDER:
        r = row[k]
        lines.append([LABEL[k], f"`{r['run']}`", fmt(r, "val_macro_f1"), fmt(r, "test_accuracy"),
                      fmt(r, "test_macro_f1"), f"{int(r['parameters']):,}",
                      f"{r['train_seconds']:.1f}" if r["train_seconds"] else "0 (no training)",
                      f"{1000 * r['test_inference_seconds']:.1f}" if not pd.isna(r["test_inference_seconds"]) else "–"])
    alphas = [r["alpha"] for r in late]
    main_md = md_table(["Model", "Run", "Val macro-F1", "Test acc.", "Test macro-F1", "Head params",
                        "Train time (s)", "Test inference, 5,915 articles (ms)"], lines)
    main_md += (f"\nValues in %, mean ± std over seeds. Late fusion weight alpha on text chosen on val per seed: {alphas}. "
                f"Improved model = best val gated run: aux weight {lam:g}, modality dropout {p:g}.\n")
    (out / "main_results.md").write_text(main_md, encoding="utf-8")

    # grid
    gated = summary[summary["model"] == "gated"].sort_values(["aux_weight", "modality_dropout"])
    lines = [[f"{r['aux_weight']:g}", f"{r['modality_dropout']:g}", fmt(r, "val_macro_f1"), fmt(r, "test_macro_f1"),
              fmt(r, "text_only_macro_f1"), fmt(r, "image_only_macro_f1"), f"{r['best_epoch']:.1f}"]
             for _, r in gated.iterrows()]
    (out / "grid.md").write_text(md_table(["Aux weight λ", "Modality dropout p", "Val macro-F1", "Test macro-F1",
                                           "Test, image removed", "Test, text removed", "Best epoch"], lines),
                                 encoding="utf-8")

    # ablation: one factor at a time from the improved model
    def gated_row(a, d):
        sel = gated[(np.isclose(gated["aux_weight"], a)) & (np.isclose(gated["modality_dropout"], d))]
        return sel.iloc[0] if len(sel) else None
    ablation = [(f"Improved (gated, λ={lam:g}, p={p:g})", imp)]
    if lam > 0 and gated_row(0, p) is not None:
        ablation.append((f"– aux losses (λ=0, p={p:g})", gated_row(0, p)))
    if p > 0 and gated_row(lam, 0) is not None:
        ablation.append((f"– modality dropout (λ={lam:g}, p=0)", gated_row(lam, 0)))
    if (lam > 0 or p > 0) and gated_row(0, 0) is not None:
        ablation.append(("Plain gated fusion (λ=0, p=0)", gated_row(0, 0)))
    ablation += [("Gate -> concatenation (M2 concat)", row["concat"]), ("Gate -> late fusion (no joint training)", row["late"]),
                 ("Image removed: text only", row["text"]), ("Text removed: image only", row["image"])]
    lines = [[n, fmt(r, "val_macro_f1"), fmt(r, "test_accuracy"), fmt(r, "test_macro_f1"),
              f"{100 * (r['test_macro_f1'] - imp['test_macro_f1']):+.2f}"] for n, r in ablation]
    (out / "ablation.md").write_text(md_table(["Configuration", "Val macro-F1", "Test acc.", "Test macro-F1",
                                               "Δ test macro-F1 vs. improved"], lines), encoding="utf-8")
    fig_ablation(ablation, out / "figures" / "ablation")

    # missing modality
    miss_rows = {"Concat (train-mean fill)": row["concat"]}
    for (a, d) in sorted({(0.0, 0.0), (lam, 0.0), (0.0, p), (lam, p)}):
        r = gated_row(a, d)
        if r is not None:
            miss_rows[f"Gated λ={a:g}, p={d:g}"] = r
    miss = pd.DataFrame(miss_rows).T[["test_macro_f1", "text_only_macro_f1", "image_only_macro_f1",
                                      "test_macro_f1_std", "text_only_macro_f1_std", "image_only_macro_f1_std"]].astype(float)
    miss.round(4).to_csv(out / "missing_modality.csv")
    lines = [[n, fmt(r, "test_macro_f1"), fmt(r, "text_only_macro_f1"), fmt(r, "image_only_macro_f1")] for n, r in miss.iterrows()]
    lines += [["Reference: text-only head", "–", fmt(row["text"], "test_macro_f1"), "–"],
              ["Reference: image-only head", "–", "–", fmt(row["image"], "test_macro_f1")]]
    (out / "missing_modality.md").write_text(md_table(["Model", "Both modalities", "Image removed", "Text removed"], lines),
                                             encoding="utf-8")
    fig_missing(miss, out / "figures" / "missing_modality")

    # per-class, confusion, curves, comparison
    per_class = pd.DataFrame({k: pd.DataFrame([m["test_per_class_f1"] for m in groups[k]]).mean()
                              for k in ("text", "image", "concat", "improved")})
    per_class["late"] = pd.DataFrame([r["test_per_class_f1"] for r in late]).mean()
    per_class.rename_axis("class").round(4).to_csv(out / "per_class_f1.csv")
    fig_per_class(per_class, out / "figures" / "per_class_delta")
    plot_confusion(groups["improved"], f"Improved: {best_run['gated']} (test, row-normalized, mean of seeds)",
                   out / "figures" / "confusion_improved")
    fig_curves(groups["improved"], out / "figures" / "learning_curves_improved")
    fig_comparison({k: row[k] for k in ORDER}, out / "figures" / "model_comparison")

    # agreement + gate
    index = pd.read_csv(args.features / "index.csv", dtype={"image_id": str})
    headlines = None
    if args.data:  # only nytimes.json is needed, not the images
        from dataset import clean_text, find_metadata
        raw = pd.read_json(find_metadata(Path(args.data)))
        raw["image_id"] = raw["image_id"].astype(str)
        headlines = raw.drop_duplicates("image_id").set_index("image_id")["headline"].map(clean_text)
    best = max(groups["improved"], key=lambda m: m["val"]["macro_f1"])
    table, vs, cases, gate_df = agreement(groups, index.set_index("image_id")["y"], best["seed"],
                                          best["classes"], headlines)
    table.to_csv(out / "modality_agreement.csv", index=False, float_format="%g")
    vs.to_csv(out / "improved_vs_concat.csv", index=False, float_format="%g")
    gate_df.to_csv(out / "gate.csv", index=False)
    if cases is not None:
        cases.to_csv(out / "fusion_cases.csv", index=False)
    fig_gate(gate_df, out / "figures" / "gate")

    # compute cost of the frozen encoders
    feats_meta = {f.stem: json.loads(f.read_text()) for f in args.features.glob("*.json") if f.name != "classes.json"}
    (out / "encoder_cost.json").write_text(json.dumps(feats_meta, indent=2))

    if args.checkpoints:
        args.checkpoints.mkdir(parents=True, exist_ok=True)
        shutil.copy(best["dir"] / "model.pt", args.checkpoints / "improved_multimodal_model.pt")
        print(f"improved_multimodal_model.pt <- {best['run']} seed{best['seed']}")

    for name in ("main_results.md", "ablation.md", "missing_modality.md", "grid.md"):
        print(f"\n## {name}\n" + (out / name).read_text(encoding="utf-8"))
    print(table.tail(1).T.to_string())
    print(vs.tail(1).T.to_string())
    print(gate_df.head(7).to_string(index=False))
    print(f"\nall M3 outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
