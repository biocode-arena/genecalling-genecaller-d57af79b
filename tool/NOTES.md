# genecaller — self-training bacterial gene caller

## Algorithm

The caller (`genecaller.py`, NumPy only) is a self-training codon-model
gene finder implemented from scratch. It enumerates stop-to-stop ORFs in
all six frames of every contig, so every candidate CDS ends at a stop
codon; errors are therefore missed genes and wrong start codons, never
wrong stops.

1. **Initial training set.** Segments of at least 300 nt are trimmed to
   their first ATG, keeping only segments whose first ATG lies within
   20 codons of the segment start (true genes start soon after the
   previous stop; long intergenic ORFs do not). If fewer than 15 ORFs
   qualify, the length/offset filters are relaxed in turn to
   (200 nt, 20 codons) and then (150 nt, any offset).
2. **Codon Markov model.** Unigram, bigram and trigram codon counts are
   collected from the training ORFs and smoothed with backoff
   order-2 → order-1 → unigram (pseudocounts α1 = α2 = 10). Scoring uses
   the log-likelihood ratio (LLR) of the model against an
   independent-nucleotide background estimated per contig.
3. **Stop-set inference.** TAA is always a stop. For TAG and TGA, the
   mean LLR of the 10 codons downstream of high-scoring ORFs (per-codon
   LLR > 0.3, at least 10 observations) is tested: a median above −0.4
   indicates coding-like sequence after the codon, so it is treated as
   sense. If the stop set changes, the model is retrained with the
   revised stops.
4. **Selection.** For every stop-to-stop segment of at least 30 codons,
   the best-scoring start codon (ATG, GTG, TTG, ATT, ATC, ATA, CTG, TTA,
   with a fixed start prior favouring ATG) is kept if its total LLR
   exceeds 15.0. Output is sorted by contig order then coordinate.

**Small-genome mode.** When the strictest initial filter yields fewer
than 100 ORFs, bigram/trigram counts are too sparse, so the model backs
off almost entirely to unigram codon frequencies (α1 = 1000, α2 = 3000)
and the LLR threshold is lowered to 5.0, since unigram LLRs are smaller.
This was fitted on the two small development genomes (see Development
results); the large-genome path is unchanged.

All parameters were fitted only on the supplied development genomes.
The caller is deterministic: no randomness, fixed tie-breaking (first
best start wins), and fixed output ordering. The thread argument is
accepted for interface compatibility; the caller is single-threaded.

## Workflow

No build step is required (`build.sh` is not needed); `run.sh` invokes
`python3 genecaller.py <genome.fna> <out.gff3> [threads]` directly.

Development validation used the supplied development mount and the
official scorer:

```sh
./genecaller/run.sh ../dev/mini/i01/genome.fna /tmp/finalrun/i01/out.gff3 8
# ... repeated for i02..i05, then scored with ../score.py (score_one)
```

Each run takes about 1 s for a ~600 kb genome and under 0.3 s for the
small genomes on the development machine. Determinism was verified by
running i04 twice (different thread arguments) and diffing the outputs;
edge cases (a 12-nt contig, an empty sequence) produce a header-only
GFF3 with exit code 0.

## References

- Salzberg, S. L., Delcher, A. L., Kasif, S. & White, O. (1999).
  Microbial gene identification using interpolated Markov models.
  *Nucleic Acids Research* 27(23), 4642–4648. (Conceptual inspiration
  for the self-training codon Markov model; no code was used.)
- Standard codon-usage / Markov-model gene-finding methodology as
  described in the bacterial genome annotation literature.

No external data, pretrained models, or third-party gene-calling
programs were used. The only dependency is NumPy.

## Development results

Measured with `../score.py` on `../dev/mini/` (i01–i05) using the final
`run.sh`. F1 is the stop-match F1; exact F1 requires the annotated
5′ coordinate as well. All items had zero invalid rows.

| item | contigs | genome (nt) | truth CDS | F1 | exact F1 | precision | recall |
|------|---------|-------------|-----------|----|----------|-----------|--------|
| i01  | 1       | 668,961     | 724       | 0.8973 | 0.7989 | 0.9277 | 0.8688 |
| i02  | 3       | 655,725     | 577       | 0.9012 | 0.7688 | 0.9449 | 0.8614 |
| i03  | 1       | 580,076     | 504       | 0.8173 | 0.7122 | 0.7638 | 0.8790 |
| i04  | 1       | 39,937      | 57        | 0.8932 | 0.7767 | 0.9787 | 0.8214 |
| i05  | 1       | 5,386       | 8         | 0.4706 | 0.4118 | 0.3077 | 1.0000 |
| mean |         |             |           | 0.7959 | 0.6937 |        |        |

Notes on the measurements:

- i03 correctly infers TGA as a sense codon (downstream median LLR
  near zero, versus −1.2 to −1.9 for true stops on i01–i02).
- Small-genome mode changed i04 from F1 0.6067 / exact 0.4719 to
  0.8932 / 0.7767, and i05 from 0.5000 / 0.5000 to 0.4706 / 0.4118
  (i05 has only 8 truth genes, so one gene moves exact F1 by ~0.09).
  The mean over the five items improved slightly (F1 0.7849 → 0.7959).
- A truth-trained order-2 model (upper bound, not usable at inference)
  reached F1 ≈ 0.99 on i01–i02, so most remaining error on large
  genomes comes from training-set contamination and start choice,
  not from the model family.

## Limits

- Bacterial-style genomes are assumed: genes are stop-to-stop ORFs with
  a small set of start codons. Eukaryotic genes (introns, splicing),
  programmed frameshifts, and multi-segment CDS are not modelled.
- Genes shorter than 30 codons (90 nt) are never reported, and genes
  whose start lies more than 20 codons after the previous stop are
  under-represented in the initial training set.
- Start-codon choice is the main error source on large genomes; no
  ribosome-binding-site model is used.
- Stop-set inference needs at least 10 high-scoring ORFs terminating in
  TAG or TGA; on very small genomes it may default to all three stops.
- The small-genome mode was fitted on only two small development
  genomes (39,937 nt and 5,386 nt); its behaviour on intermediate-size
  genomes (roughly 50–200 kb) is unmeasured, as is performance on
  genomes with GC content outside the development range (0.25–0.48).
- Runtime and memory on multi-megabase genomes were not measured;
  the implementation is O(genome length) in time and memory.
