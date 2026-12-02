import torch
import esm

# Charger ESM-2 (modèle 150M, parfait pour commencer)
model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
batch_converter = alphabet.get_batch_converter()
model = model.cuda()  # sur le GPU
model.eval()

data = [("ex1", "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLA")]
labels, strs, toks = batch_converter(data)
toks = toks.cuda()

with torch.no_grad():
    out = model(toks, repr_layers=[30])
reprs = out["representations"][30]
print("Shape embeddings:", reprs.shape)   # attendu : torch.Size([1, len+2, 640])
print("OK — ESM-2 tourne sur ton GPU")
