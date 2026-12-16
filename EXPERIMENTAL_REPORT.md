# Live Singing to Lyrics

## A comparative study of AI-based song identification

CSCI 5511 • University of Minnesota • Samuel Bhat • Experimental handoff, December 16, 2026

**Fuzzy passage matching recovered 98 of 120 known-song windows (81.7%) from one singer’s recordings.** Exact containment recovered 10 (8.3%). Fuzzy matching gained 88 correct identifications without losing any of the exact baseline’s successes. It also falsely accepted three of 36 out-of-catalog windows. The measured trade-off favors fuzzy matching for this prototype. The tested local language model frequently abstained and reduced top-1 accuracy. No authenticated UMN model result is available.

These observations address a recorded-singing proxy for the proposed live task. They come from 26 distinct held-out songs, with six correlated windows per song. The source contains a single studio singer. The microphone passed a short capture check. No live human performance was evaluated.

## 1. Question and experimental unit

How accurately and quickly can retrieval identify a song when the recognized words contain errors? Does a language model improve ranking enough to justify extra computation? The unit scored is one audio window. The unit resampled for uncertainty is the song. All four methods receive the same frozen Whisper query for each window. Neither the song label nor its reference words are given to a predictor. The local catalog contains authorized texts for all known identities, including distractors. Search resolves web results using catalog titles only.

A. Radford et al. [1] provide the basis for using a pretrained recognizer without additional training. Berendes et al. [2] observed substantial variability between sung versions in a classical repertoire, motivating a separate measure of recognition quality. Mesaros and Virtanen [3] studied matching recognized singing against lyrics. The present experiment isolates downstream ranking by holding ASR fixed. Choi et al. [4] provide the aligned performance data. Studies of source separation [5] motivate a future test with actual accompaniment. The controlled added noise in this study is a different intervention. Sun et al. [6] provide a precedent for listwise language-model ranking, while Chung et al. [7] describe instruction tuning behind the smaller model used for our local pointwise experiment.

## 2. Data and rights

The source is KAIST’s [Children’s Song Dataset, record 4785016](https://doi.org/10.5281/zenodo.4785016), an annotated recording collection [4]. The [release description](https://github.com/equal-singer/CSD) specifies one professional vocalist, two keys per song and edited studio takes. This study uses the English “a” versions only. The recordings are real human singing. Noise was generated digitally. There are no synthesized voices or synthetic text trials in the study. The toy example cited in the proposal lacks executable inputs and is excluded.

The [license and attribution record](data/README.md) identifies the authors, source, changes and [CC BY-NC-SA 4.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). Preserve these when transferring adapted data. Only the authorized catalog supplies displayed lyrics.

| Partition | Unique songs | Windows | Used for |
|---|---:|---:|---|
| Known development | 5 | 30 | Threshold choice |
| Unknown development | 2 | 12 | Threshold choice |
| Known test | 20 | 120 | Primary identification and WER |
| Unknown test | 6 | 36 | False identification and rejection |
| Catalog distractors | 5 | 0 | Additional retrieval competitors |

There are 30 catalog texts, 33 source performances and 198 distinct audio files. Development and test share the singer but no song identity. Song selection was by convenience from the release. The [configuration](experiments/csd.json) fixes all IDs and reference lengths. [Manifest rows](data/manifest.csv) record provenance, song, singer, condition, offset, reference, seed and SHA-256. A second build produced identical audio hashes for all 198 windows and an identical catalog and manifest after normalizing output paths. See the [verification record](results/regeneration.json).

### Matched conditions

Each recording was decoded to 16 kHz mono. Three nested prefixes of 5, 10 and 15 seconds began 250 ms before the first annotated note. Each had a matched version with white Gaussian noise at +5 dB SNR. For clean samples $x$, noise $z$, and $r(v)=\sqrt{\sum_i v_i^2/n}$, the pre-attenuation mixture was

$$
u = x + z\,\frac{r(x)}{r(z)}10^{-5/20},\qquad
y = \frac{u}{\max(1,\|u\|_\infty/0.999)} .
$$

Scaling the whole mixture preserves the specified SNR before PCM quantization. Noise seeds are $5511+100i+t$ for numeric song ID $i$ and duration $t$. Signal RMS includes rests. The results describe this one noise level and realization per window.

### Reference construction

The released lyric text was reconciled with the timed phonetic syllables before ASR. Word counts include a final word when its last sung syllable reaches its midpoint within the window. Sustains and multi-syllable words required explicit prefix counts. Two phonetic discrepancies in en022a and en045a were handled on the reference side as documented in [data notes](data/README.md). Both conditions share the same reference. **WER is an annotation-based estimate.** Independent human listening verification of the boundaries and actual words remains outstanding. Prefix indexing and references drawn from the same release favor the catalog’s spelling and arrangement. Matching never sees the prefix counts.

## 3. Implementation and algorithms

### Local transcription and normalization

The [ASR provenance](results/asr/provenance.json) identifies Windows 11, Python 3.14.7, Intel Core i7-1165G7 with four physical cores, approximately 15.4 GiB visible RAM and Intel Iris Xe graphics. Inference used four CPU threads, INT8, faster-whisper 1.2.1 and CTranslate2 4.9.3. The English [base checkpoint](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c) is pinned by revision and individual SHA-256 hashes. See the [environment lock](requirements.txt) and [study configuration](experiments/study.json).

Each window was processed once for the study in a seeded shuffle (5511). Beam size was 3, temperature 0, English fixed, previous-text conditioning disabled, timestamps disabled and VAD disabled. No lyrics prompt, fine-tuning or reference-based repair was used. The timer exhausted the lazy segment iterator. The [frozen transcript log](results/asr/transcripts.jsonl) contains raw outputs, normalized queries, edit counts and runtimes. All retrieval conditions joined to this log by clip and audio hash.

The common normalizer applies Unicode NFKC and case folding, removes straight and curly apostrophes, extracts ASCII alphanumeric runs and joins with one space. This splits hyphens while preserving contractions as a single token. It includes no synonym, numeral or pronunciation substitution. Fewer than three tokens causes abstention for every method. One test query fell below that minimum.

### Exact and fuzzy retrieval

Exact lookup accepts a contiguous, whole-token occurrence of the complete query anywhere in a normalized song. Matching IDs are sorted lexicographically. It does not guess on no match.

For $m$ query words, the local index enumerates passages at every word offset of lengths $\max(1,\mathrm{round}(am))$ for $a\in\{0.75,1,1.25\}$. If a requested length exceeds the song length, the whole song is the only passage for that size. Passage lists are cached by song and length. With $d_I$ the character insertion/deletion edit distance, including normalized spaces, the [RapidFuzz ratio](https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html#rapidfuzz.fuzz.ratio) gives

$$
S(s,q)=\max_{p\in P_s(q)}100\left(1-\frac{d_I(q,p)}{|q|+|p|}\right).
$$

Rank unique songs by descending $S$ and break ties by ascending ID. Retain the best passage, offset and score per song in the first five. The fuzzy decision abstains when the best score is below 60. Otherwise it returns the full ranked pool. This cutoff was chosen on development windows only. Top-3 therefore measures the returned list after abstention. Ungated rankings are analyzed separately.

The exact search scans the catalog. Fuzzy search scans up to three sets of overlapping passages per song. A straightforward dynamic-programming implementation would require time proportional to $\sum_{p}|q||p|$ for a query. RapidFuzz supplies optimized comparisons. The project code implements the passage construction, aggregation, abstention, paired evaluation and reporting. Whisper, CTranslate2, PyAV, PortAudio, RapidFuzz, JiWER, ONNX Runtime and Matplotlib supply pretrained inference or library operations. There was no model training.

### Web retrieval

The working web condition used the [MediaWiki search API](https://www.mediawiki.org/wiki/API:Search) against English Wikipedia. The query used up to the first eight normalized words, without a song title, to limit query length. Among the first ten pages, preserve search order, match whole catalog titles or a small fixed alias list, prefer the longest alias within a page and deduplicate IDs. Unmapped pages produce no candidate. The [resolver](src/web_search.py) contains all aliases. This measures a restricted web index plus title resolution. It cannot establish general search-engine performance or recognize named unknown songs outside the catalog. Exact title spelling, article availability and alias coverage matter.

The study logged dated titles and URLs. Four HTTP 200 responses initially failed validation. A [recovery pass](results/study/web_recovery.json) resolved three using cached responses for identical queries and one with a fresh request. Original failures remain in the [raw predictions](results/study/predictions.jsonl). All 156 test decisions were available after recovery. There were 115 experimental HTTP attempts including the recovery request, 44 final cache hits and one short-query abstention. The results depend on the index as queried on December 16, 2026.

### Local language-model reranking

A quantized [FLAN-T5 base ONNX conversion](https://huggingface.co/Xenova/flan-t5-base/tree/c6a1b98a4a35e1063d88edaceef4dc52cf3b2784) of [Google’s instruction-tuned model](https://huggingface.co/google/flan-t5-base) [7] ran via ONNX Runtime 1.32.0 with four CPU threads. This supplementary condition was added when Gateway authentication was unavailable. The [prompt and weights](experiments/flan.json) are fixed. For each of the same five passages **before fuzzy rejection**, a pointwise prompt asks whether it matches the noisy transcript. The model receives no song title, reference, fuzzy score or other candidates. One batch per eligible query yields first-step logits $z_y,z_n$ for tokens 4273 and 150. Rank by

$$
L(q,p)=100\,\frac{\exp z_y}{\exp z_y+\exp z_n}.
$$

Ties preserve fuzzy order. This score is conditional on two token alternatives and has no demonstrated probability calibration. Return the ranked candidates only if the maximum reaches 50. The procedure made no generative API calls. The saved [model run](results/study/local_lm/run.json) and [scores](results/study/local_lm/predictions.jsonl) distinguish this model from a hosted chat reranker. Some repetitive ASR outputs led to unusually long inputs. The implementation did not truncate them.

### Development selection and Gateway status

For each threshold $\tau$, maximize $(A_{1,\mathrm{dev}}(\tau)+R_{\mathrm{dev}}(\tau))/2$, giving equal weight to identification and unknown rejection. Ties prefer the larger threshold. The [fuzzy grid](results/study/calibration.csv) tested 50 through 95 in steps of five. At 60 it achieved 18/30 known and 12/12 unknown. The [FLAN grid](results/study/local_lm/calibration.csv) used 0 through 90 in steps of ten plus 95, 99 and 100. Its optimum at 50 had just 1/30 known and 12/12 unknown. The latter objective was only 0.517. This was a weak selection signal on seven development songs. Neither threshold was readjusted after test scoring.

The [UMN client](src/llm_client.py) targets JSON-schema chat completions. It validates a permutation of supplied IDs or an empty list, caches by content, records requested and returned model identifiers, usage and timing, and estimates token cost as $(n_i p_i+n_o p_o)/10^6$ in USD when prices and usage are available. Retry counts, cache hits and failures are distinct. The [official guide](https://aigateway.umn.edu/gateway/using-api-keys) shows the chat interface. The [catalog](https://aigateway.umn.edu/gateway/models-and-costs) lists the default gpt-5.4-nano and separately flags models with web search. The [live OpenAPI schema](https://api.aigateway.umn.edu/openapi.json) exposes model discovery, chat, search and search-tool discovery. These routes do not prove that a particular team has a provisioned search engine. Both anonymous discovery requests returned 401 in the [setup check](results/gateway_setup.json). Authenticated ranking, general web search, actual model access, billable token use and price are unmeasured. Parser and failure-path tests do not establish successful remote execution.

## 4. Metrics and findings

Let $K$ be known windows, $U$ unknown windows, $y_i$ the song and $P_i$ the returned list. Top-$k$ accuracy is $|K|^{-1}\sum_{i\in K}\mathbf{1}[y_i\in P_i[1:k]]$ using the first $k$ entries. Unknown rejection is $R=|U|^{-1}\sum_{i\in U}\mathbf{1}[P_i=\varnothing]$. False acceptance is $1-R$. Candidate recall@5 is top-5 membership before the gate. Abstention counts as a miss on known songs. Unresolved API errors are separate from decisions. No unresolved errors remain in this comparison.

| Method | Correct / 120 | Top-1 | Top-3 | Known abstentions | Unknown rejected / 36 | False accepts |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 10 | 8.3% | 8.3% | 110 | 36 (100%) | 0 |
| Fuzzy | 98 | 81.7% | 81.7% | 19 | 33 (91.7%) | 3 |
| Wikipedia | 43 | 35.8% | 35.8% | 77 | 36 (100%) | 0 |
| Local FLAN-T5 | 15 | 12.5% | 15.8% | 99 | 35 (97.2%) | 1 |

The [paired estimates](results/study/paired.csv) use 5,000 resamples of 20 test song IDs with replacement, retaining each song’s six paired outcomes. Seed 20261216 fixes the draws. Fuzzy minus exact was **+73.3 percentage points** with a 95% percentile interval of +64.2 to +81.7. FLAN minus fuzzy was **−69.2 points** [−77.5, −60.8]. The latter lost 83 correct decisions and gained none. These intervals describe song variability under this sampling scheme. They do not capture singer variability, threshold-selection uncertainty or changes to the web index.

### How many errors came from rejection?

The target was among the top five in 112/120 cases (93.3%). Eight failures were unavoidable for any reranker restricted to those pools. In the [ungated diagnostic](results/study/ablation.csv), fuzzy ranked 107 first and 109 in the first three. FLAN ranked 43 first and 86 in the first three. The thresholds discarded nine correct first choices for fuzzy and 28 for FLAN. Without the gate each method falsely accepted all 36 unknown windows. Thus both the pointwise ranking and the development cutoff contributed to FLAN's low top-1 result. This observation applies to the tested prompt and model only.

### Robustness and word errors

Each cell below contains 20 known windows. Percentages for the four methods are top-1 accuracy. WER is pooled across words.

| Duration | Input | WER | Exact | Fuzzy | Wikipedia | FLAN-T5 |
|---|---|---:|---:|---:|---:|---:|
| 5 s | Original | 36.7% | 30% | 95% | 40% | 20% |
| 5 s | +5 dB SNR | 71.1% | 5% | 70% | 20% | 5% |
| 10 s | Original | 28.6% | 10% | 100% | 50% | 30% |
| 10 s | +5 dB SNR | 62.2% | 5% | 70% | 25% | 5% |
| 15 s | Original | 63.3% | 0% | 95% | 55% | 5% |
| 15 s | +5 dB SNR | 110.7% | 0% | 60% | 25% | 10% |

![Top-1 identification by clip length and noise](results/study/figures/accuracy.png)

**Figure 1.** Fuzzy matching identified 58/60 original windows and 40/60 noisy windows. Longer clips did not consistently help. Exact and FLAN values coincide at 5 and 10 seconds in the noisy condition.

Using JiWER word alignments, pooled $\mathrm{WER}=\sum(S+D+I)/\sum N$, for substitutions, deletions, insertions and reference words. Known windows produced $(692+98+560)/2002=67.4\%$. Median per-window WER was 50.0%. For all 156 test windows the pooled value was $(866+155+752)/2664=66.6\%$. The [error breakdown](results/study/asr_summary.csv) shows 16 windows above 100% due to insertions. The distribution is skewed. Known original and noisy WER were 47.2% and 87.7% respectively.

![WER and identification by error band](results/study/figures/transcription.png)

**Figure 2.** On known songs, fuzzy identified 61/61 windows at or below 50% WER and 37/59 above it. These are descriptive [error bands](results/study/wer_bands.csv). WER depends on the unknown reference and cannot serve as a deployment-time decision rule.

### Latency and cost

Times are milliseconds on this host. Model loading, recording duration and deliberate web pacing are excluded. Whisper execution had p50 808.8 and p95 1,158.0. File decoding had p50 24.5 and p95 37.4. Per-window processing time adds file decode, shared ASR and retrieval before taking percentiles. The initial Whisper model constructor took 477.4 ms and the FLAN constructor 1,277.2 ms. Model downloads and imports were outside those timers.

| Method | Timed windows | Retrieval p50 | Retrieval p95 | Processing p50 | Processing p95 |
|---|---:|---:|---:|---:|---:|
| Exact | 156 | 0.069 | 0.129 | 834.0 | 1,188.0 |
| Fuzzy | 156 | 2.7 | 17.6 | 836.1 | 1,193.3 |
| Wikipedia | 112 | 288.9 | 562.8 | 1,138.6 | 1,535.3 |
| Local FLAN-T5 | 156 | 274.0 | 553.9 | 1,095.8 | 1,664.7 |

![Per-stage median and 95th-percentile processing times](results/study/figures/latency.png)

**Figure 3.** The dot marks the median and the end tick marks p95. The horizontal axis is logarithmic. Local FLAN includes saved fuzzy retrieval time plus reranking. Wikipedia measures request and resolution, omits cache hits, includes the short-query decision and adds the measured failed request time for an uncached recovery. Network and FLAN collection overlapped for part of the run. Host and service load limit timing precision. Replaying cached results cannot recreate live network latency.

A nominal ten-second listening window plus median ten-second fuzzy processing yields about 10.87 seconds from window start. This is a projection from [file-processing measurements](results/study/latency_by_window.csv). No live end-to-end latency distribution was measured. Local inference and the public index incurred no metered model API expense. Local energy, hardware, network and labor costs were not priced. FLAN processed 64,465 nonpadding encoder tokens across test pairs. This count has no Gateway billing implication.

## 5. Failure analysis

The [failure CSV](results/study/failures.csv) can be joined to the [raw transcripts](results/asr/transcripts.jsonl) and [pre-gate candidates](results/study/test_pools.jsonl) by clip ID.

- **Spelling and substitution tolerance.** On en004a_10_clean (Bingo), two errors among 27 words defeated exact containment. Fuzzy's first score was 93.9 against 51.1 for the next song. FLAN also ranked Bingo first but rejected its score of 44.5.
- **Repetition overwhelmed a recognizable opening.** On en022a_15_clean (Joy to the World), 201 insertions against 23 reference words led to 900% WER. Fuzzy still placed the target first, but its 39.2 score failed the cutoff. This single example contributed 201 of the 263 known original-condition insertions.
- **Generic hallucination.** On en001a_05_noise (Alphabet, absent from the catalog), a repeated expression of thanks produced a 70.6 match to We Wish You a Merry Christmas. Two other false accepts came from the same unknown song, Three Bears. The observed false acceptance rate therefore rests on only two distinct unknown identities with errors.
- **Wrong evidence and rejection.** On en014a_10_noise (The First Noel), generic words about time of day led to My Grandfather’s Clock at 68.4. On en041a_10_noise the recognizer produced only a single token and all methods abstained. Different failure mechanisms require different remedies.

## 6. Interpretation and handoff

The simplest supported recommendation is local fuzzy matching for this catalog. Approximate passage retrieval tolerated many recognition errors while adding only a few milliseconds at the median. Automated rejection was consequential. The value of a stronger hosted reranker is unresolved. The most informative next comparison is to run the UMN client over these same frozen outputs and pools, verify its chat schema, and report the incremental gains, losses, errors, usage and timing. Keep the local FLAN result as a separate condition.

The proposed 30-song catalog and 120 known test windows were achieved with a licensed archival corpus. Departures include a single edited performer, beginning-only windows, digitally added white noise, annotation-derived WER, Wikipedia coverage, and a compact local pointwise model in place of a verified hosted listwise run. The convenience sample, tiny unknown-development partition, repeated nursery-song phrases, and potential pretrained familiarity with common lyrics all constrain generalization. The study did not test independent singers, live venues, accompaniment, unseen arrangements, continuous alignment or a broad commercial catalog.

The [README](README.md) provides full commands, including offline regeneration of the tables and figures. The [per-clip CSV](results/study/per_clip.csv) contains 624 final method decisions. The [summary](results/study/summary.csv), [conditions](results/study/conditions.csv), [LaTeX table](results/study/tables.tex) and [vector figures](results/study/figures/) are ready for manuscript preparation. Use the booktabs package for the LaTeX table. Archive the raw logs with the paper. Do not describe this handoff as a submitted report or as a live-singer validation.

## References and reading notes

Numbering here follows this handoff. These publication records and relevant source passages were checked for the stated methodological connections. The final manuscript should integrate the literature in its own citation order.

[1] A. Radford et al., “[Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html),” in *Proc. ICML*, PMLR 202, pp. 28492–28518, 2023.

[2] H.-U. Berendes, S. Schwär, and M. Müller, “[Lyrics Transcription in Western Classical Music with Whisper: A Case Study on Schubert’s Winterreise](https://aclanthology.org/2024.nlp4musa-1.3/),” in *Proc. NLP4MusA*, pp. 11–16, 2024.

[3] A. Mesaros and T. Virtanen, “[Automatic Recognition of Lyrics in Singing](https://link.springer.com/article/10.1155/2010/546047),” *EURASIP J. Audio Speech Music Process.*, Art. 546047, 2010.

[4] S. Choi, W. Kim, S. Park, S. Yong, and J. Nam, “[Children’s Song Dataset for Singing Voice Research](https://archives.ismir.net/ismir2020/latebreaking/000018.pdf),” *ISMIR Late-Breaking Demo Extended Abstracts*, 2020.

[5] J. Syed, I. Meresman Higgs, O. Cífka, and M. Sandler, “[Exploiting Music Source Separation for Automatic Lyrics Transcription with Whisper](https://arxiv.org/abs/2506.15514),” arXiv:2506.15514, 2025. Cited here via the available preprint.

[6] W. Sun et al., “[Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents](https://aclanthology.org/2023.emnlp-main.923/),” in *Proc. EMNLP*, pp. 14918–14937, 2023.

[7] H. W. Chung et al., “[Scaling Instruction-Finetuned Language Models](https://jmlr.org/papers/v25/23-0870.html),” *J. Mach. Learn. Res.*, vol. 25, no. 70, pp. 1–53, 2024.
