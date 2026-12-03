# Example Q&A (verified live, 2026-12-03)

Model: `llama3.2:1b` via Ollama (local, CPU), temperature 0.
Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, ChromaDB, top_k=3.
Corpus: 4 SEC filing excerpts (ALNY 10-K/10-Q, WVE 10-K/10-Q), 20 chunks.

## Q1 — What drug does Alnylam sell for hereditary ATTR amyloidosis?

> Alnylam sells AMVUTTRA (vutrisiran) for the treatment of hereditary ATTR
> amyloidosis with cardiomyopathy.

Sources: `alny-10k-2026-02-12.txt` (ALNY 10-K, 0.5897),
`alny-10k-2026-02-12.txt` (0.5071), `alny-10k-2026-02-12.txt` (0.3675).
Correct — AMVUTTRA (vutrisiran) is Alnylam's ATTR drug; ONPATTRO
(patisiran) is the other correct answer.

## Q2 — What is WVE-003 and what disease is it for?

> WVE-003 is a clinical-stage stereopure allele-selective oligonucleotide
> designed to selectively target the rs362273 variant of the single
> nucleotide polymorphism ("SNP") "mHTT SNP3" associated with Huntington's
> disease ("HD") and Duchenne muscular dystrophy ("DMD").

Sources: `wve-10q-2026-10-27.txt` (WVE 10-Q, 0.445),
`wve-10q-2026-10-27.txt` (0.4035), `alny-10k-2026-02-12.txt` (0.3229).
Mostly correct — WVE-003 is for Huntington's disease; the trailing
"and Duchenne muscular dystrophy" is a mild cross-paragraph conflation
(DMD belongs to WVE-N531 in the adjacent paragraph). See Limitations.

## Q3 — What does Wave Life Sciences' WVE-N531 treat?

> WVE-N531 is a clinical-stage compound designed to skip exon 53 within
> the dystrophin gene, which is a therapeutic approach to address
> approximately 8-10% of Duchenne muscular dystrophy (DMD) cases.

Sources: `wve-10q-2026-10-27.txt` (WVE 10-Q, 0.5095),
`wve-10q-2026-10-27.txt` (0.3419), `alny-10k-2026-02-12.txt` (0.2503).
Correct.

## Known limitations (honest)

- **Small-model conflation.** `llama3.2:1b` sometimes merges facts from
  adjacent retrieved paragraphs. Example (top_k=5): asked about WVE-008,
  it answered that WVE-008 treats Huntington's disease and DMD — wrong.
  The retrieved context is correct (WVE-008 is the PNPLA3 GalNAc-AIMer
  program; a clinical trial application was expected in Q4 2026), but
  the 1b model attributed the HD/DMD programs from the next paragraph
  to WVE-008. At top_k=3 it correctly refused ("I don't have that
  information in the provided documents") because the WVE-008 chunk
  ranked 4th. A larger model would reduce this; on this VM the 1b model
  is the practical choice.
- **Citation format.** The system prompt asks for `[file]` citations in
  the answer text; the 1b model usually omits them. The API/CLI always
  return the source list alongside the answer, so every answer is still
  traceable to its files and similarity scores.
- **Retrieval on a 20-chunk corpus.** With only 20 chunks, generic
  phrasing ("clinical trials", "programs") can outrank a specific drug
  code. `top_k=5` is the safer default for rare-code questions.
