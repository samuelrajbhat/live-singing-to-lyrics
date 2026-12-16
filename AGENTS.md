# Working agreement

Run from the Project directory with .venv/Scripts/python.exe. Use pytest and ruff before handoff. The proposal and conversation handoff live one folder above. Preserve both.

- Study retrieval on a single frozen ASR output per clip. Keep exact, fuzzy and reranking paired. Web search has a different collection. Never supply labels, reference text or clip IDs to a predictor.
- Keep song groups disjoint across calibration and test. Version all data, configurations, model revisions and source changes. Keep previous results intact. Never optimize using test predictions.
- Only use authorized recordings and texts. Apply the dataset attribution and license to derivatives. No personal audio, credentials or raw remote caches in Git. Only send public material to approved endpoints. All remote LLM calls go through src/llm_client.py and the UMN AI Gateway.
- Separate actual singing, noise augmentations and any synthetic text. Missing responses are errors, never evidence of rejection. Report denominators and group uncertainty by song.
- Maintain PROGRESS.md, DECISIONS.md and EXPERIMENTAL_REPORT.md with actual evidence. Identify limitations and paper sources. Do not claim a live or authenticated test without evidence.
