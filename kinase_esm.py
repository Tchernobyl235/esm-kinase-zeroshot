import urllib.request
import torch
import esm
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KINASES = {
    "EGFR": "P00533",
    "BRAF": "P15056",
    "AKT1": "P31749",
    "SRC":  "P12931",
    "ABL1": "P00519",
}

def fetch_fasta(acc):
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    with urllib.request.urlopen(url, timeout=30) as r:
        text = r.read().decode()
    seq = "".join(line.strip() for line in text.splitlines() if not line.startswith(">"))
    return seq

def main():
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.cuda().eval()

    records = []
    for name, acc in KINASES.items():
        seq = fetch_fasta(acc)
        print(f"{name:4s} {acc}  longueur = {len(seq)} aa")
        records.append((name, seq))

    batch_labels, batch_strs, batch_tokens = batch_converter(records)
    batch_tokens = batch_tokens.cuda()

    with torch.no_grad():
        out = model(batch_tokens, repr_layers=[30])
    reps = out["representations"][30]

    mean_emb = []
    for i, (name, seq) in enumerate(records):
        emb = reps[i, 1:len(seq) + 1].mean(dim=0).cpu().numpy()
        mean_emb.append(emb)
    mean_emb = np.array(mean_emb)
    np.save("kinase_embeddings.npy", mean_emb)

    norm = mean_emb / np.linalg.norm(mean_emb, axis=1, keepdims=True)
    sim = norm @ norm.T
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(sim, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(KINASES))); ax.set_xticklabels([n for n, _ in records])
    ax.set_yticks(range(len(KINASES))); ax.set_yticklabels([n for n, _ in records])
    for i in range(len(records)):
        for j in range(len(records)):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_title("Similarité cosinus — embeddings ESM-2 (moyennes)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig("kinase_similarity.png", dpi=150)
    print("Figure enregistrée : kinase_similarity.png")

    i = 0
    seq = records[0][1]
    per_res = reps[i, 1:len(seq) + 1].norm(dim=1).cpu().numpy()
    fig2, ax2 = plt.subplots(figsize=(12, 3))
    ax2.plot(per_res)
    ax2.set_xlabel("Position du résidu (EGFR, P00533)")
    ax2.set_ylabel("Norme L2 de l'embedding")
    ax2.set_title("Signal par résidu — ESM-2 150M")
    fig2.tight_layout()
    fig2.savefig("egfr_per_residue.png", dpi=150)
    print("Figure enregistrée : egfr_per_residue.png")

if __name__ == "__main__":
    main()
