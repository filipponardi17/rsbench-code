"""
Paesaggio completo per XOR a n=4: conteggio esatto per TUTTI i 2^16 sottoinsiemi
di pattern. Serve a capire (i) quali valori puo' assumere il conteggio,
(ii) quanti esempi servono al minimo per raggiungere il pavimento (192),
(iii) da cosa dipende il conteggio (rango affine dei pattern su GF(2)?).
"""
import itertools, collections, csv, os
import numpy as np
from exact_count import xor_data, pattern_mask, _maps

n = 4
gs, ys = xor_data(n)
masks = np.array([pattern_mask(g, y, n) for g, y in zip(gs, ys)])  # (16, M)
packed = np.packbits(masks, axis=1)  # bitset per velocita'
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

def affine_rank(S):
    if len(S) == 0:
        return -1
    base = gs[S[0]]
    vecs = [(gs[i] ^ base) for i in S[1:]]
    if not vecs:
        return 0
    M = np.array(vecs) % 2
    r = 0
    M = M.copy()
    for c in range(n):
        piv = [i for i in range(r, len(M)) if M[i, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for i in range(len(M)):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r

by_size = collections.defaultdict(collections.Counter)
by_rank = collections.defaultdict(collections.Counter)
min_size_floor = None
for mask_bits in range(1 << 16):
    S = [i for i in range(16) if mask_bits >> i & 1]
    if S:
        acc = np.bitwise_and.reduce(packed[S], axis=0)
        c = int(POP[acc].sum())
    else:
        c = len(_maps(n)[0])
    by_size[len(S)][c] += 1
    by_rank[affine_rank(S)][c] += 1
    if c == 192 and (min_size_floor is None or len(S) < min_size_floor):
        min_size_floor = len(S)

os.makedirs("out", exist_ok=True)
with open("out/landscape_by_size.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["n_patterns", "count", "n_subsets"])
    for k in sorted(by_size):
        for c, m in sorted(by_size[k].items()):
            w.writerow([k, c, m])
print("valori possibili del conteggio:", sorted({c for k in by_size for c in by_size[k]}))
print("minimo #pattern per arrivare a 192:", min_size_floor)
for k in sorted(by_size):
    tot = sum(by_size[k].values())
    print(f"|S|={k:2d}: P(count=192)={by_size[k][192]/tot:.3f}  distrib={dict(sorted(by_size[k].items()))}")
print("\nconteggio vs rango affine dei pattern:")
for r in sorted(by_rank):
    print(f"  rango affine {r:2d}: {dict(sorted(by_rank[r].items()))}")
