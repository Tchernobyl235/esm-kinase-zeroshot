import csv
import urllib.request
import torch
import esm
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Variants curés (numérotation UniProt = numérotation clinique, vérifiée)
VARIANTS = [
    # gene, acc, position, ref, alt, label (1 = pathogène/driver, 0 = bénin)
    ("EGFR", "P00533", 719, "G", "S", 1),  # G719S — driver onclogénique
    ("EGFR", "P00533", 768, "S", "I", 1),  # S768I — driver
    ("EGFR", "P00533", 790, "T", "M", 1),  # T790M — résistance (oncogénique)
    ("EGFR", "P00533", 858, "L", "R", 1),  # L858R — driver
    ("EGFR", "P00533", 861, "L", "Q", 1),  # L861Q — driver
    ("BRAF", "P15056", 600, "V", "E", 1),  # V600E — driver
    ("EGFR", "P00533", 521, "R", "K", 0),  # R521K — polymorphisme bénin (rs2227983)
]

def fetch_fasta(acc):
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    with urllib.request.urlopen(url, timeout=30) as r:
        text = r.read().decode()
    return "".join(l.strip() for l in text.splitlines() if not l.startswith(">"))

def main():
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.cuda().eval()
    tok = alphabet.get_idx

    seqs = {}
    for gene, acc, *_ in VARIANTS:
        if acc not in seqs:
            seqs[acc] = fetch_fasta(acc)

    # Vérification de cohérence des résidus de référence
    for gene, acc, pos, ref, alt, label in VARIANTS:
        real = seqs[acc][pos - 1]
        assert real == ref, f"{gene} pos {pos}: attendu {ref}, trouvé {real}"
    print("Vérification ref residues : OK")

    rows = []
    for gene, acc, pos, ref, alt, label in VARIANTS:
        seq = seqs[acc]
        labels, strs, toks = batch_converter([("wt", seq)])
        toks = toks.cuda()
        mask_idx = alphabet.mask_idx
        toks[0, pos] = mask_idx
        with torch.no_grad():
            out = model(toks)
        logits = out["logits"][0, pos]
        logp = torch.log_softmax(logits.float(), dim=-1)
        ref_id = tok(ref)
        alt_id = tok(alt)
        score = float(logp[alt_id] - logp[ref_id])
        rows.append((gene, f"{ref}{pos}{alt}", ref, pos, alt, label, score))
        print(f"{gene:4s} {ref}{pos}{alt:2s}  score logLR = {score:+.3f}  ({'pathogène' if label else 'bénin'})")

    # AUC (pathogènes "plus délétères" = score plus bas)
    labels = np.array([r[5] for r in rows])
    scores = np.array([r[6] for r in rows])
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    auc = np.mean([1.0 if p < n else (0.5 if p == n else 0.0) for p in pos_scores for n in neg_scores])
    print(f"\nAUC (pathogènes < bénins) = {auc:.3f}  (n={len(rows)}, preuve de concept seulement)")

    with open("variant_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "variant", "ref", "pos", "alt", "label", "score_logLR"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#d62728" if r[5] == 1 else "#2ca02c" for r in rows]
    ax.barh([r[1] for r in rows], [r[6] for r in rows], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("logLR zero-shot (ESM-2 150M) — plus négatif = plus délétère")
    ax.set_title("Effet prédit de variants EGFR/BRAF\n(rouge = oncogénique, vert = bénin)")
    fig.tight_layout()
    fig.savefig("variant_zeroshot.png", dpi=150)
    print("Fichiers écrits : variant_scores.csv, variant_zeroshot.png")

if __name__ == "__main__":
    main()
