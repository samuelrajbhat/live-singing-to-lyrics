# Live Singing to Lyrics

A CSCI 5511 research prototype for identifying English songs from short sung excerpts. The default application runs locally. The study freezes Whisper transcripts once and compares exact containment, fuzzy passage matching, Wikipedia full-text search and local FLAN-T5 reranking. The UMN Gateway adapter is opt-in.

**Start with [the experimental report](EXPERIMENTAL_REPORT.md)** for the measured results, mathematical definitions, caveats and sources. [Generated tables](results/study/tables.md), [per-clip CSV](results/study/per_clip.csv), [figures](results/study/figures/), [dataset notes](data/README.md), [decision record](DECISIONS.md) and [progress log](PROGRESS.md) accompany it.

## Run on this Windows machine

The project folder already has a prepared virtual environment, recordings, model files, catalog and frozen results. From PowerShell in this directory run

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p -m src.demo --file data/audio/en004a_10_clean.wav
& $p -m src.demo --mic 10
```

The microphone command listens for one window after model loading. Sing a catalog song, such as Mary Had a Little Lamb. The terminal prints the transcript and displays local lyrics when the fuzzy score reaches the development threshold. The default input is 16 kHz mono. List devices with `& $p -m sounddevice` and select one using `--device 1` if needed. No audio is retained by default. To keep an authorized recording, add `--save data/private/take01.wav`. Existing files are protected. Use `--file` for a short recording. The demo processes the whole file.

## Rebuild from a clean checkout

Tested on 64-bit Windows 11, Python 3.14.7. The lock file includes the Windows dependencies, tests and formatting tools. PyAV 16.1.0 is pinned for faster-whisper compatibility. The initial downloads require internet access and several GB of disk space. No separate FFmpeg executable, GPU, API key or cloud account is needed for the local study.

```powershell
python -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install -r requirements.txt
& $p -m pip check
& $p -m src.fetch
& $p -m src.prepare
& $p -m pytest -q
& $p -m ruff check src tests
```

The original CSD archive is about 1.85 GB. To run only the demo with the distributed catalog and existing study threshold, replace the fetch and prepare steps with `& $p -m src.fetch --model-only`. Read the [noncommercial license and attribution](data/README.md) before using the data. Local FLAN weights download at the first invocation of `src.local_lm`. After that, local inference is offline.

## Reproduce or inspect the experiments

Recreate the published tables and figures offline from stored predictions without model inference or network requests.

```powershell
& $p -m src.report results/study
```

For a new local experiment use fresh output directories. Existing evaluation folders are protected against accidental replacement. A partially completed ASR directory is resumable when the inputs and environment match.

```powershell
& $p -m src.transcribe results/asr_new
& $p -m src.evaluate results/asr_new results/local_new
& $p -m src.local_lm results/local_new
& $p -m src.report results/local_new
& $p -m src.demo --file data/audio/en029a_05_clean.wav --run results/local_new
```

To reproduce the retrieval comparison on the **original frozen transcripts**, use the following sequence. It sends up to eight normalized transcript tokens per query to English Wikipedia. Only run the web experiment on public data. Internet results can change over time. The cache in `.cache/responses` avoids repeat calls. A replay may have very few uncached latency observations. Use the archived study for its original timing results.

```powershell
& $p -m src.evaluate results/asr results/comparison_new --remote wikipedia
& $p -m src.retry_web results/comparison_new
& $p -m src.local_lm results/comparison_new
& $p -m src.report results/comparison_new
```

The recovery command handles invalid HTTP 200 responses once after collection and preserves original predictions. Authorization or rate-limit failures are never turned into abstentions. Search is restricted to the Wikipedia index. The optional UMN search adapter accepts a configured search tool for broader coverage.

## University of Minnesota AI Gateway

No remote generative service other than the [UMN AI Gateway](https://aigateway.umn.edu/gateway/) is used. The included anonymous [connectivity record](results/gateway_setup.json) received HTTP 401. The live authenticated schema, model availability and team search tools still require verification.

1. In the [Gateway UI](https://api.aigateway.umn.edu/ui/) create or use an appropriately scoped, budget-limited virtual key. [UMN key instructions](https://aigateway.umn.edu/gateway/using-api-keys) describe team access. Keep secrets out of Git and chat.
2. If `.env` does not exist, use `Copy-Item .env.example .env`. Set `UMN_API_KEY` in that local file or in the environment. The allowed base is `https://api.aigateway.umn.edu` with optional `/v1`. Use a chat-completions model with JSON schema support. The default is `gpt-5.4-nano`. Review [model availability, classification and rates](https://aigateway.umn.edu/gateway/models-and-costs) before use. For another model set `UMN_MODEL` and both price fields in USD per million tokens. Unavailable rates remain blank in the results.
3. Run discovery and one small, potentially billable compatibility check. This uses a non-study prompt. Check that the requested model is available and the chat field has a validated ranking. Plain discovery omits `--chat` and makes no inference call.
4. With the probe verified, run a separate experiment. This can make up to one initial chat call per eligible test query, plus transient retries. Review your key budget before starting. The prompt contains public normalized ASR and candidate passages only. Never send microphone data, private content or sensitive text through these commands.

```powershell
& $p -m src.llm_client --chat --out results/private_gateway_probe.json
& $p -m src.evaluate results/asr results/gateway_new --remote llm
& $p -m src.report results/gateway_new
```

Set `UMN_SEARCH_TOOL` only if a team-provisioned non-generative search engine is available. The optional `--remote wikipedia llm umn_web` runs all three web services in a single evaluation. A search-enabled generative model is a different method. The adapter uses the actual `/search` route described by [UMN's OpenAPI schema](https://api.aigateway.umn.edu/openapi.json). Model/tool discovery does not guarantee permission to execute requests. Timeouts and bounded retries are set via `.env`. Bodies and headers from failed requests are excluded from the logs.

## Files for the reporting agent

| Path | Purpose |
|---|---|
| [PROJECT_SPEC.md](PROJECT_SPEC.md), [AGENTS.md](AGENTS.md) | Scope and working agreement |
| [experiments](experiments/) | Dataset split, prefix lengths, RNG seeds, model settings, retrieval grids, local prompt |
| [data/manifest.csv](data/manifest.csv), [data/catalog.json](data/catalog.json) | Ground truth and authorized local lyrics |
| [results/asr](results/asr/) | Raw transcripts, edit counts, file hashes, runtime and hardware |
| [results/study](results/study/) | Predictions, failed attempts, recovery, original timing, pool scores, analysis CSVs, Markdown and LaTeX tables |
| [results/study/local_lm](results/study/local_lm/) | Quantized local FLAN configuration, calibration and pointwise scores |
| [results/study/figures](results/study/figures/) | Vector PDF and SVG plus 320 dpi PNG |
| [src](src/), [tests](tests/) | Python source and repeatable checks |

The course submission and final IEEE manuscript are separate from this engineering handoff. No synthetic text score from the original proposal is imported.
