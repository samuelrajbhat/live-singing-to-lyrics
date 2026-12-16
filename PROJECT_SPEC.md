# Live Singing to Lyrics

CSCI 5511, University of Minnesota, Samuel Bhat. Target date December 16, 2026 per current instructions.

How well can text retrieval recover song identity from an imperfect English singing transcript, and at what latency and cost? The primary comparison uses the same Whisper transcript for exact containment, approximate passage search and optional UMN reranking. Evaluate web retrieval separately. Demonstrate authorized lyric display for short microphone windows and existing files.

Target 30 catalog songs, 20 in-catalog test songs, matched 5, 10 and 15 second windows with and without noise, held-out development songs and out-of-catalog tests. Track top-1, top-3, candidate recall, WER, unknown rejection, failures, timings and usage. See DECISIONS.md for departures and EXPERIMENTAL_REPORT.md for the measured protocol. Multi-ASR benchmarking, continuous alignment and training are outside the primary question.
