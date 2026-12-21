#!/usr/bin/env python3
"""Self-training bacterial gene caller.

Enumerates stop-to-stop ORFs in all six frames, trains an order-2 codon
Markov model on long ORFs trimmed to their first ATG, infers which of
TAG/TGA are sense codons from downstream sequence context, then scores
every ORF against an independent-nucleotide background and reports the
best-scoring start for each segment above a log-likelihood-ratio threshold.
When the initial training set is small (<100 ORFs), the model backs off
almost entirely to unigram codon frequencies with a lower threshold.

Usage: genecaller.py <genome.fna> <out.gff3> [threads]
Only NumPy is used, for array arithmetic.  The caller is deterministic:
no randomness, fixed tie-breaking, output sorted by contig order then
coordinate.
"""

import math
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}

CODON_INDEX = {}
for _i, _a in enumerate("ACGT"):
    for _j, _b in enumerate("ACGT"):
        for _k, _c in enumerate("ACGT"):
            CODON_INDEX[_a + _b + _c] = (_i * 4 + _j) * 4 + _k
CODON_LIST = [None] * 64
for _k, _v in CODON_INDEX.items():
    CODON_LIST[_v] = _k

STARTS = {"ATG", "GTG", "TTG", "ATT", "ATC", "ATA", "CTG", "TTA"}
START_IDX = {CODON_INDEX[s] for s in STARTS}
STOP_ALL = {CODON_INDEX[s] for s in ("TAA", "TAG", "TGA")}
TAA = CODON_INDEX["TAA"]
TAG = CODON_INDEX["TAG"]
TGA = CODON_INDEX["TGA"]
ATG = CODON_INDEX["ATG"]

# Tunable parameters (fitted on the supplied development genomes only).
MIN_CODONS = 30          # minimum ORF length in codons (90 nt)
INIT_MIN_NT = 300        # minimum segment length for initial training
INIT_MAX_OFFSET = 20     # first ATG must lie within this many codons of segment start
INIT_FALLBACKS = [(300, 20), (200, 20), (150, 999)]
INIT_MIN_TRAIN = 15      # relax initial-training filters below this many ORFs
SCORE_THRESHOLD = 15.0   # minimum total LLR for a reported CDS
ALPHA1 = 10.0            # order-1 backoff pseudocount
ALPHA2 = 10.0            # order-2 backoff pseudocount
# Small-genome mode: when the strict initial filter yields fewer than
# SMALL_TRAIN_MAX ORFs, bigram/trigram counts are too sparse to trust, so
# back off almost entirely to the unigram codon model (large pseudocounts)
# and use a lower total-LLR threshold, since unigram LLRs are smaller.
SMALL_TRAIN_MAX = 100
SMALL_ALPHA1 = 1000.0
SMALL_ALPHA2 = 3000.0
SMALL_SCORE_THRESHOLD = 5.0
DOWNSTREAM_LEN = 10      # codons examined after a stop for stop-set inference
DOWNSTREAM_PC = 0.3      # per-codon LLR needed to count an ORF in the test
DOWNSTREAM_MIN_N = 10    # minimum observations to call a codon sense
DOWNSTREAM_MEDIAN_THR = -0.4  # median downstream LLR above this => sense codon

START_PRIOR = {
    ATG: math.log(0.85),
    CODON_INDEX["GTG"]: math.log(0.07),
    CODON_INDEX["TTG"]: math.log(0.05),
}
for _c in ("ATT", "ATC", "ATA", "CTG", "TTA"):
    START_PRIOR[CODON_INDEX[_c]] = math.log(0.01)


# ---------------------------------------------------------------------------
# Sequence handling
# ---------------------------------------------------------------------------

def read_fna(path):
    """Return [(name, sequence)] in file order."""
    records = {}
    order = []
    name = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                records[name] = []
                order.append(name)
            elif name is not None:
                records[name].append(line.upper())
    return [(n, "".join(records[n])) for n in order]


def encode(seq):
    """Encode A/C/G/T as 0..3, anything else as 4."""
    arr = np.full(len(seq), 4, dtype=np.uint8)
    raw = np.frombuffer(seq.encode(), dtype=np.uint8)
    for base, code in BASE.items():
        arr[raw == ord(base)] = code
    return arr


def revcomp_arr(arr):
    comp = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    return comp[arr[::-1]]


def codon_array(arr, frame):
    """Codon indices for one frame; -1 where a codon contains a non-ACGT base."""
    n = (len(arr) - frame) // 3
    if n <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
    a = arr[frame:frame + 3 * n].reshape(n, 3)
    valid = np.all(a < 4, axis=1)
    idx = np.full(n, -1, dtype=np.int32)
    idx[valid] = (a[valid, 0].astype(np.int32) * 4 + a[valid, 1]) * 4 + a[valid, 2]
    return idx, valid


def find_segments(idx, stop_idx):
    """Stop-to-stop segments as (start, stop) codon-index pairs; the stop
    codon itself is at index `stop` and is excluded from the segment body."""
    segs = []
    s = 0
    for i, c in enumerate(idx):
        if c in stop_idx:
            segs.append((s, i))
            s = i + 1
    return segs


def bg_logprob(arr):
    """Independent-nucleotide background log-probability for each codon."""
    counts = np.bincount(arr[arr < 4], minlength=4).astype(float)
    if counts.sum() == 0:
        p = np.full(4, 0.25)
    else:
        p = counts / counts.sum()
    logp = np.zeros(64)
    for idx in range(64):
        logp[idx] = math.log(p[idx // 16] * p[(idx // 4) % 4] * p[idx % 4])
    return logp


# ---------------------------------------------------------------------------
# Order-2 codon Markov model
# ---------------------------------------------------------------------------

def train_order2(codon_lists):
    """Count unigram, bigram and trigram codon statistics."""
    uni = np.zeros(64)
    tr1 = np.zeros((64, 64))
    tr2 = np.zeros((64, 64, 64))
    for lst in codon_lists:
        lst = np.asarray(lst)
        m = lst >= 0
        uni += np.bincount(lst[m], minlength=64)
        for a, b in zip(lst[:-1], lst[1:]):
            if a >= 0 and b >= 0:
                tr1[a, b] += 1
        for a, b, c in zip(lst[:-2], lst[1:-1], lst[2:]):
            if a >= 0 and b >= 0 and c >= 0:
                tr2[a, b, c] += 1
    return uni, tr1, tr2


def make_probs(uni, tr1, tr2, alpha1=ALPHA1, alpha2=ALPHA2):
    """Smoothed log-probabilities with backoff order-2 -> order-1 -> unigram."""
    p0 = (uni + 1.0) / (uni.sum() + 64)
    p1 = (tr1 + alpha1 * p0[None, :]) / (tr1.sum(axis=1, keepdims=True) + alpha1)
    denom = tr2.sum(axis=2, keepdims=True) + alpha2
    p2 = (tr2 + alpha2 * p1[None, :, :]) / denom
    return np.log(p0), np.log(p1), np.log(p2)


# ---------------------------------------------------------------------------
# Initial training set
# ---------------------------------------------------------------------------

def _init_orfs(contigs, minnt, max_offset, stop_idx):
    """Long stop-to-stop segments trimmed to their first ATG, keeping only
    segments whose first ATG lies within `max_offset` codons of the segment
    start (true genes start soon after the previous stop; long intergenic
    ORFs do not)."""
    lists = []
    for _name, seq in contigs:
        arr = encode(seq)
        for sarr in (arr, revcomp_arr(arr)):
            for frame in range(3):
                idx, _ = codon_array(sarr, frame)
                for s, e in find_segments(idx, stop_idx):
                    if e - s + 1 < minnt // 3:
                        continue
                    cand = [p for p in range(s, e) if idx[p] == ATG]
                    if cand and cand[0] - s <= max_offset:
                        lists.append(idx[cand[0]:e])
    return lists


def init_train(contigs, stop_idx):
    """Train the initial model, relaxing filters if too few ORFs qualify."""
    for minnt, max_offset in INIT_FALLBACKS:
        lists = _init_orfs(contigs, minnt, max_offset, stop_idx)
        if len(lists) >= INIT_MIN_TRAIN or (minnt, max_offset) == INIT_FALLBACKS[-1]:
            return train_order2(lists)
    return train_order2([])


# ---------------------------------------------------------------------------
# Stop-set inference
# ---------------------------------------------------------------------------

def downstream_stats(contigs, lp, stop_idx):
    """For high-scoring ORFs, the mean LLR per codon of the `DOWNSTREAM_LEN`
    codons following the terminating stop (same frame).  A true stop is
    followed by non-coding sequence (negative LLR); a sense codon is
    followed by continuing coding sequence (LLR near or above zero)."""
    logp0, logp1, logp2 = lp
    res = {TAA: [], TAG: [], TGA: []}
    for _name, seq in contigs:
        arr = encode(seq)
        for _strand, sarr in (("+", arr), ("-", revcomp_arr(arr))):
            bg = bg_logprob(sarr)
            for frame in range(3):
                idx, _ = codon_array(sarr, frame)
                llr = np.zeros(len(idx))
                a = idx[:-2]; b = idx[1:-1]; c = idx[2:]
                mask = (a >= 0) & (b >= 0) & (c >= 0)
                llr[2:][mask] = logp2[a[mask], b[mask], c[mask]] - bg[c[mask]]
                if len(idx) >= 2 and idx[0] >= 0 and idx[1] >= 0:
                    llr[1] = logp1[idx[0], idx[1]] - bg[idx[1]]
                if len(idx) >= 1 and idx[0] >= 0:
                    llr[0] = logp0[idx[0]] - bg[idx[0]]
                for s, e in find_segments(idx, stop_idx):
                    if e - s + 1 < MIN_CODONS:
                        continue
                    cand = [p for p in range(s, e) if idx[p] == ATG]
                    if not cand:
                        continue
                    p = cand[0]
                    if llr[p:e].sum() / (e - p) < DOWNSTREAM_PC:
                        continue
                    down = llr[e + 1:e + 1 + DOWNSTREAM_LEN]
                    if len(down) >= 5:
                        res[idx[e]].append(float(down.mean()))
    return res


def infer_stop_set(contigs, lp):
    """TAA is always a stop.  TAG/TGA are treated as sense codons when the
    downstream test shows coding-like sequence after them."""
    res = downstream_stats(contigs, lp, STOP_ALL)
    stops = {TAA}
    for codon in (TAG, TGA):
        vals = np.array(res[codon])
        if len(vals) >= DOWNSTREAM_MIN_N and np.median(vals) > DOWNSTREAM_MEDIAN_THR:
            continue  # sense codon
        stops.add(codon)
    return stops


# ---------------------------------------------------------------------------
# Scoring and selection
# ---------------------------------------------------------------------------

def score_segments(contigs, logp0, logp1, logp2, stop_idx, start_prior):
    """For every stop-to-stop segment, find the best-scoring start codon.
    Returns candidate dicts with genomic coordinates resolved later."""
    out = []
    for name, seq in contigs:
        arr = encode(seq)
        for strand, sarr in (("+", arr), ("-", revcomp_arr(arr))):
            bg = bg_logprob(sarr)
            for frame in range(3):
                idx, _ = codon_array(sarr, frame)
                llr = np.zeros(len(idx))
                a = idx[:-2]; b = idx[1:-1]; c = idx[2:]
                mask = (a >= 0) & (b >= 0) & (c >= 0)
                llr[2:][mask] = logp2[a[mask], b[mask], c[mask]] - bg[c[mask]]
                if len(idx) >= 2 and idx[0] >= 0 and idx[1] >= 0:
                    llr[1] = logp1[idx[0], idx[1]] - bg[idx[1]]
                if len(idx) >= 1 and idx[0] >= 0:
                    llr[0] = logp0[idx[0]] - bg[idx[0]]
                cum = np.cumsum(llr)
                for s, e in find_segments(idx, stop_idx):
                    if e - s + 1 < MIN_CODONS:
                        continue
                    best = -1e18
                    bestp = None
                    for p in range(s, e):
                        if idx[p] not in START_IDX:
                            continue
                        total = 0.0
                        if idx[p] >= 0:
                            total += logp0[idx[p]] - bg[idx[p]]
                        if p + 1 <= e - 1 and idx[p] >= 0 and idx[p + 1] >= 0:
                            total += logp1[idx[p], idx[p + 1]] - bg[idx[p + 1]]
                        if p + 2 <= e - 1:
                            total += cum[e - 1] - cum[p + 1]
                        total += start_prior.get(idx[p], -5.0)
                        if total > best:
                            best = total
                            bestp = p
                    if bestp is not None:
                        out.append({
                            "name": name, "strand": strand, "frame": frame,
                            "start": bestp, "stop": e, "total": float(best),
                            "ncod": e - bestp,
                        })
    return out


def to_gff_coords(cand, seq_len):
    sp = cand["frame"] + 3 * cand["start"]
    ep = cand["frame"] + 3 * cand["stop"] + 2
    if cand["strand"] == "+":
        return sp + 1, ep + 1
    return seq_len - ep, seq_len - sp


def call_genes(contigs):
    """Full pipeline: initial model, stop-set inference, final selection."""
    # Decide small-genome mode from the strictest initial filter alone.
    n_primary = len(_init_orfs(contigs, INIT_FALLBACKS[0][0],
                               INIT_FALLBACKS[0][1], STOP_ALL))
    if n_primary < SMALL_TRAIN_MAX:
        alpha1, alpha2, threshold = SMALL_ALPHA1, SMALL_ALPHA2, SMALL_SCORE_THRESHOLD
    else:
        alpha1, alpha2, threshold = ALPHA1, ALPHA2, SCORE_THRESHOLD
    uni, tr1, tr2 = init_train(contigs, STOP_ALL)
    lp = make_probs(uni, tr1, tr2, alpha1=alpha1, alpha2=alpha2)
    stops = infer_stop_set(contigs, lp)
    if stops != STOP_ALL:
        uni, tr1, tr2 = init_train(contigs, stops)
        lp = make_probs(uni, tr1, tr2, alpha1=alpha1, alpha2=alpha2)
    cands = score_segments(contigs, *lp, stops, START_PRIOR)
    lens = {n: len(s) for n, s in contigs}
    preds = []
    for c in cands:
        if c["ncod"] >= MIN_CODONS and c["total"] > threshold:
            left, right = to_gff_coords(c, lens[c["name"]])
            preds.append((c["name"], left, right, c["strand"], c["total"]))
    return preds


def write_gff3(path, contigs, preds):
    order = {n: i for i, (n, _s) in enumerate(contigs)}
    preds = sorted(preds, key=lambda p: (order[p[0]], p[1], p[2], p[3]))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("##gff-version 3\n")
        for i, (name, left, right, strand, score) in enumerate(preds, 1):
            handle.write(
                f"{name}\tgenecaller\tCDS\t{left}\t{right}\t{score:.3f}\t"
                f"{strand}\t.\tID=cds_{i}\n"
            )


def main(argv):
    if len(argv) < 3:
        sys.stderr.write("usage: genecaller.py <genome.fna> <out.gff3> [threads]\n")
        return 2
    contigs = read_fna(argv[1])
    preds = call_genes(contigs)
    write_gff3(argv[2], contigs, preds)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
