# Development log

## 2026-12-16

- Inspected both inputs and the empty project directory. Preserved the primary retrieval comparison.
- Checked the UMN documentation and live OpenAPI description. Anonymous model listing returned 401. No key detected during initial setup.
- Created a Windows Python 3.14 virtual environment, froze dependencies and checked CPU INT8 and default microphone availability.
- Verified the base.en checkpoint, downloaded the CSD archive and matched its published MD5. Inspected the phonetic annotations and set reference prefix counts and song groups before ASR.
- The recorded-file test exposed an incompatible PyAV 19.1.0 argument. Pinned PyAV 16.1.0 and verified decoding and dependency consistency. A 250 ms nonpersistent device check produced 4,000 mono frames. No live singing trial was conducted.
- Prepared 30 catalog songs, 198 studio-singing windows, 42 development and 156 held-out windows. Generated all 198 transcripts once for the main comparison.
- Ran the exact, fuzzy and Wikipedia methods. Four Wikipedia responses initially failed validation. Three were recovered from identical cached lookups and one with a fresh request. All original errors remain logged.
- Scored the identical five-passage pools with a local FLAN-T5 base model and a separate development-selected gate. Its results are independent of the pending UMN test.
- Regenerated the catalog, manifest and every waveform in a temporary directory. All hashes matched. Replayed all three local methods independently from frozen transcripts and confirmed all 468 test rankings and their identification metrics matched.
- Tested the terminal demo on en004a_10_clean. It identified Bingo. Verified the 624 scored decisions and generated CSVs, Markdown, LaTeX and three figures in PDF, SVG and PNG. Report formatting and diagnostic scripts were finalized after prediction collection. The core inference sources match the recorded digests.
- Final offline suite passed all 31 tests, including WER, replay of web title resolution and validation of all 624 decisions. Ruff and pip check passed. A fallback run requesting both UMN methods with no credentials still produced the complete local results and explicitly marked both unavailable. See the project README for commands.

## Pending external evidence

- A UMN virtual key is needed locally for model discovery, chat schema verification and hosted reranking. A provisioned non-generative search tool is needed to test UMN's general search endpoint. The restricted Wikipedia experiment is complete.
- A live study needs authorized new performances and human reference review. Existing annotations support the recorded-singing WER estimate. No unknown live performance should be counted as a test result.
- The report is an engineering and research handoff for the manuscript author. No course submission has been made.
