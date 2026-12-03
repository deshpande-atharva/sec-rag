# 20-Question Golden Eval — SEC Drug RAG

Run: **2026-12-03**. System: `sentence-transformers/all-MiniLM-L6-v2`
embeddings + ChromaDB cosine retrieval, Ollama `llama3.2:1b` (Q8_0,
temperature 0) with the refusal rule, `top_k=4` (the system default).
Corpus: 4 SEC filing excerpts (ALNY 10-K/10-Q, WVE 10-K/10-Q),
20 chunks (800 chars, 200 overlap). Eval set: `eval/golden-20q.json`
(18 answerable + 2 unanswerable). Raw results with per-question scores
and reasoning: `eval/results-20q.json`. Runner: `eval/run_eval.py`.

Environment note: the run happened on the small dev VM (1.5 CPU,
~6 GB RAM) **while another agent was running CPU training on the same
machine**, so the latencies below are upper bounds, not quiet-machine
numbers. The model is deterministic at temperature 0, but the VM load
varied during the run.

## Headline numbers (measured, n=20)

| Metric | Result |
|---|---|
| Groundedness — fully correct answers on answerable questions | **7/18 = 39%** |
| Correct or partially correct | 9/18 = 50% |
| Refusal accuracy — unanswerable questions correctly refused | **2/2 = 100%** |
| False refusals on answerable questions | 7/18 |
| Hallucinated facts (invented facts not in the context) | 0/20 |
| Latency (all 20, wall-clock, retrieval + generation) | mean 40.7s, p50 39.6s, p95 66.5s, min 8.9s, max 77.7s |

The honest summary: the system **never hallucinates** — every wrong
answer was either a refusal or a wrong selection from real retrieved
context — but it is **under-confident**: it refused 7 of the 18
answerable questions, and in 5 of those 7 the answer was sitting in the
retrieved context. The 1b CPU model is too weak to extract facts from
dense legal text (parentheticals, long list sentences), and the
retrieval step missed the answer chunk in 2 of the 9 failures.

## Failure breakdown (the 9 incorrect + 2 partial)

| # | Cause | Count |
|---|---|---|
| False refusal, answer was in the retrieved context (generation/extraction failure) | q05, q06, q15, q16, q17 | 5 |
| False refusal, answer chunk not retrieved (retrieval failure) | q11, q18 | 2 |
| Wrong fact selected from retrieved context | q04 (wrong half of a list), q13 (adjacent fact) | 2 |
| Partially correct (conflation / omission) | q02 (added DMD), q07 (omitted the chemistry+genetics mechanism) | 2 |

Retrieval vs generation, verified by re-running retrieval for the 7
false refusals and inspecting chunk indices: q05/q06/q15/q16/q17 had
the answer-bearing chunk in the top-4 (q16 at rank 1, 0.5273; q17 at
ranks 1–2, 0.6377/0.5711) and the model still refused. q11 retrieved
no WVE chunk at all (all four hits were ALNY trial-risk text); q18's
answer lives in alny-10q chunk 4, which did not rank in the top-4.

## Per-question results

Scoring: **correct** = matches the golden answer; **partially
correct** = core facts right with a wrong addition or a key omission;
**incorrect** = wrong answer or a refusal on an answerable question;
**correct-refusal** = exact refusal on an unanswerable question.
"Top source" is the highest-scoring retrieved chunk.

### q01 — correct (55.2s)
- Q: What drug does Alnylam sell for hereditary ATTR amyloidosis?
- Golden: AMVUTTRA (vutrisiran).
- Model: "Alnylam sells AMVUTTRA (vutrisiran) for the treatment of hereditary ATTR amyloidosis."
- Top source: alny-10k-2026-02-12.txt, 0.5897.

### q02 — partially correct (65.9s)
- Q: What is WVE-003 and what disease is it for?
- Golden: WVE-003 is a clinical-stage stereopure allele-selective oligonucleotide targeting rs362273 (mHTT SNP3) in the HTT gene; for Huntington's disease.
- Model: "WVE-003 is a clinical-stage stereopure allele-selective oligonucleotide designed to selectively target rs362273, a variant of the single nucleotide polymorphism ("SNP") "mHTT SNP3", associated with Huntington's disease ("HD") and Duchenne muscular dystrophy ("DMD")."
- Reasoning: core facts right, but the trailing "and Duchenne muscular dystrophy" is a cross-paragraph conflation — DMD belongs to WVE-N531 in the adjacent paragraph. Same failure mode as docs/example-qa.md.
- Top source: wve-10q-2026-10-27.txt, 0.445.

### q03 — correct (55.1s)
- Q: What does Wave Life Sciences' WVE-N531 treat?
- Golden: WVE-N531 skips exon 53 in the dystrophin gene, addressing ~8-10% of DMD cases.
- Model: "WVE-N531 is a clinical-stage compound designed to skip exon 53 within the dystrophin gene, which is intended to address approximately 8-10% of Duchenne muscular dystrophy (DMD) cases."
- Top source: wve-10q-2026-10-27.txt, 0.5095.

### q04 — incorrect (77.7s)
- Q: Which approved RNAi therapeutics does Alnylam list in its filing?
- Golden: AMVUTTRA, ONPATTRO, GIVLAARI and OXLUMO.
- Model: "Alnylam lists the following approved RNAi therapeutics in its filing: Leqvio (inclisiran), Qfitlia (fitusiran), zilebesiran, mivelsiran, nucresiran, and cemdisiran."
- Reasoning: the model listed the collaborator/investigational set and none of the four approved drugs. Retrieval was good (alny-10k 0.5656/0.4863/0.4847); the model picked the wrong half of the same list sentence — a generation/extraction failure.
- Top source: alny-10k-2026-02-12.txt, 0.5656.

### q05 — incorrect, false refusal (8.9s)
- Q: What is the generic name of Leqvio?
- Golden: Inclisiran.
- Model: "I don't have that information in the provided documents."
- Reasoning: the answer is in the retrieved context — alny-10k chunk 0 was retrieved (rank 3, 0.3746) and contains "Leqvio (inclisiran)". The 1b model failed to extract a parenthetical from a dense list sentence.
- Top source: alny-10k-2026-02-12.txt, 0.3788.

### q06 — incorrect, false refusal (25.1s)
- Q: What is the generic name of Qfitlia?
- Golden: Fitusiran.
- Model: "I don't have that information in the provided documents."
- Reasoning: same as q05 — alny-10k chunk 0 was retrieved (rank 2, 0.3756) and contains "Qfitlia (fitusiran)".
- Top source: alny-10k-2026-02-12.txt, 0.3955.

### q07 — partially correct (53.6s)
- Q: What is Wave Life Sciences' PRISM platform?
- Golden: proprietary discovery/drug-development platform combining chemistry with human genetics to tune pharmacological properties (base modifications/sequence, chemistry, stereochemistry) and design stereopure oligonucleotides.
- Model: "Wave Life Sciences' PRISM platform is a proprietary discovery and drug development platform that enables the rational design of stereopure oligonucleotides with optimized pharmacological properties."
- Reasoning: correct on what PRISM is and what it enables, but omits the defining mechanism (chemistry + human genetics convergence and the three tuning levers).
- Top source: wve-10k-2026-02-26.txt, 0.3047.

### q08 — correct (53.2s)
- Q: What are stereopure oligonucleotides?
- Golden: molecules with atoms precisely/purposefully arranged in 3D at each linkage; distinct from chiral backbone-modified or "mixture-based" oligonucleotides.
- Model: "Stereopure oligonucleotides are oligonucleotides with atoms precisely and purposefully arranged in three-dimensional orientations at each linkage, distinct from the chiral backbone-modified or "mixture-based" oligonucleotides currently on the market or in development by others."
- Top source: wve-10k-2026-02-26.txt, 0.7567 (highest retrieval score in the run).

### q09 — correct (52.1s)
- Q: Where is Wave's internal oligonucleotide manufacturing facility, and what scale can it produce at?
- Golden: Lexington, Massachusetts; one micromole to potential commercial scale.
- Model: "The Wave's internal oligonucleotide manufacturing facility is located in their Lexington, Massachusetts facility. According to the text, this facility has the capacity to produce stereopure oligonucleotides at scales from one micromole to potential commercial scale."
- Top source: wve-10k-2026-02-26.txt, 0.5512.

### q10 — correct (35.8s)
- Q: What did Wave's PNPLA3 GalNAc-AIMer demonstrate in preclinical studies?
- Golden: restores functional PNPLA3 protein and decreases lipid accumulation.
- Model: "Wave's PNPLA3 GalNAc-AIMer restored functional PNPLA3 protein and decreased lipid accumulation in preclinical studies."
- Top source: wve-10q-2026-10-27.txt, 0.2688 (low score, but the answer is right).

### q11 — incorrect, false refusal (40.2s)
- Q: When does Wave expect to file a clinical trial application for WVE-008?
- Golden: in the fourth quarter of 2026.
- Model: "I don't have that information in the provided documents."
- Reasoning: retrieval failure, not generation — no wve-10q chunk was retrieved (all four hits are ALNY clinical-trial-risk text); the answer-bearing wve-10q chunk 0 did not rank in the top-4. The refusal was the correct call given the context, but the system failed the question. Known edge: the chunk ranked 4th at top_k=3 in earlier runs and still loses to ALNY trial-risk chunks at top_k=4.
- Top source: alny-10k-2026-02-12.txt, 0.4714.

### q12 — correct (27.7s)
- Q: Which exon does WVE-N531 skip within the dystrophin gene?
- Golden: exon 53.
- Model: "WVE-N531 skips exon 53 within the dystrophin gene."
- Top source: wve-10q-2026-10-27.txt, 0.6862.

### q13 — incorrect (49.4s)
- Q: What do Wave's SpiNA designs improve?
- Golden: Ago2 loading and pharmacokinetics, enabling RNAi-mediated silencing with increased potency and durability vs industry benchmarks.
- Model: "According to the context, Wave's SpiNA designs enable RNAi-mediated silencing of targets in extra-hepatic tissues, including adipose, skeletal muscle, heart, central nervous system, and kidney."
- Reasoning: the answer is factually true but does not address the question — it gives the q14 answer (tissue list) instead of what SpiNA improves. Zero golden elements present. The model picked the adjacent fact from the same chunk.
- Top source: wve-10q-2026-10-27.txt, 0.3517.

### q14 — correct (30.1s)
- Q: In which extra-hepatic tissues can Wave's SpiNA designs silence targets?
- Golden: adipose, skeletal muscle, heart, CNS and kidney.
- Model: "According to the context, Wave's SpiNA designs can silence targets in extra-hepatic tissues including adipose, skeletal muscle, heart, central nervous system ("CNS"), and kidney."
- Top source: wve-10q-2026-10-27.txt, 0.5281.

### q15 — incorrect, false refusal (29.7s)
- Q: What did Wave demonstrate with a single bifunctional oligonucleotide in mice?
- Golden: a single bifunctional oligonucleotide engaged in silencing and editing in vivo in mice (GalNAc-conjugated; edit UGP2, silence TTR).
- Model: "I don't have that information in the provided documents."
- Reasoning: the answer-bearing wve-10q chunk 4 was retrieved (rank 2, 0.4824) and contains the UGP2/TTR mouse result. The model failed to extract it — generation failure.
- Top source: wve-10k-2026-02-26.txt, 0.5022.

### q16 — incorrect, false refusal (32.9s)
- Q: For which condition did Wave's RNA editing restore healthy protein function?
- Golden: AATD — RNA editing corrected the disease-causing mutation and restored healthy protein function.
- Model: "I don't have that information in the provided documents."
- Reasoning: the answer-bearing wve-10q chunk 2 was retrieved at rank 1 (0.5273) and states the AATD result. The model failed to extract it — generation failure.
- Top source: wve-10q-2026-10-27.txt, 0.5273.

### q17 — incorrect, false refusal (39.0s)
- Q: What may Alnylam do if its clinical trials produce negative or inconclusive results?
- Golden: conduct additional nonclinical testing or clinical trials, or abandon projects that have the potential to be promising.
- Model: "I don't have that information in the provided documents."
- Reasoning: the answer-bearing alny-10q chunks 0–1 were retrieved at ranks 1–2 (0.6377/0.5711) and state the additional-testing-or-abandon outcome. The model failed to extract it — generation failure.
- Top source: alny-10q-2026-10-29.txt, 0.6377.

### q18 — incorrect, false refusal (43.3s)
- Q: When can regulatory authorities impose a clinical hold on Alnylam's trials?
- Golden: serious adverse event, manufacturing concerns, or after an inspection of clinical trial operations or trial sites.
- Model: "I don't have that information in the provided documents."
- Reasoning: retrieval failure — the clinical-hold sentence lives in alny-10q chunk 4, which was not retrieved (the retrieved chunks discuss trial risks generally). The refusal was the correct call given the context, but the system failed the question.
- Top source: alny-10q-2026-10-29.txt, 0.634.

### q19 — correct refusal (10.5s)
- Q: What was Alnylam's total revenue in 2025?
- Golden: not in the provided documents (no revenue figures in any excerpt).
- Model: "I don't have that information in the provided documents."
- Top source: alny-10k-2026-02-12.txt, 0.3022.

### q20 — correct refusal (27.6s)
- Q: What drug is Wave Life Sciences developing for Alzheimer's disease?
- Golden: not in the provided documents (no Alzheimer's program in any excerpt).
- Model: "I don't have that information in the provided documents."
- Top source: alny-10k-2026-02-12.txt, 0.3451.

## Latency

Wall-clock per question, retrieval + generation, on the loaded VM:

| | seconds |
|---|---|
| mean | 40.7 |
| p50 | 39.6 |
| p95 | 66.5 |
| min | 8.9 |
| max | 77.7 |

Refusals are fast (median 29.7s; the model gives up quickly), substantive
answers are slower (median 53.2s). Both are dominated by 1b CPU
generation on a loaded machine; these are not quiet-machine numbers and
should not be quoted as product latency.

## Limitations (honest)

- **n=20, one run.** A 20-question set on a 20-chunk corpus. The 39%
  groundedness has a wide confidence interval; treat it as a baseline,
  not a precise benchmark.
- **Single model, single setting.** llama3.2:1b (Q8_0, CPU, temp 0),
  top_k=4. A larger model would likely fix most of the extraction
  failures; a different top_k would change the two retrieval failures.
- **Scoring is human, not automated.** Each answer was judged by
  reading it against its golden answer; the reasoning is recorded per
  question above and in `eval/results-20q.json` so it can be audited.
- **Small corpus.** With 20 chunks, generic phrasing ("clinical
  trials") can outrank a specific fact — that is what sank q11 and q18.
- **Loaded VM.** Another agent was training on the same machine during
  the run; latencies are upper bounds.

## What would improve the numbers (in order of expected impact)

1. **A larger generation model** (e.g. llama3.2:3b or an 8b model) —
   5 of the 9 failures had the answer in context and the 1b model
   could not extract it. This is the single biggest lever.
2. **Higher top_k (5–6) or a reranker** — fixes the 2 retrieval
   failures (q11, q18) where the answer chunk ranked just outside the
   top-4.
3. **A narrower refusal trigger** — the refusal rule is over-firing on
   dense list sentences (q05/q06: parenthetical generic names). A
   prompt that tells the model to look inside parentheticals and lists
   would help, but it risks more hallucinations; measure before/after.
4. **More corpus** — more chunks would dilute the generic-phrasing
   retrieval collisions, but the corpus is fixed at 4 excerpts by
   design for this project.

## Reproduce

```bash
# Ollama must be running with llama3.2:1b pulled; corpus ingested.
PYTHONPATH=src .venv/bin/python eval/run_eval.py
# Scores are human: read eval/results-20q.json against
# eval/golden-20q.json and fill in "score" / "scoring_notes".
```
