# Transcripts

Live LLM episodes are written here by `LLMProposer` (one JSON file per episode).
Each transcript records the task, shape, model, token usage, every tool call with
validated arguments and its structured result, and the final submitted variant.
`kernelagent search --strategy llm --replay <file>` replays the recorded
proposal sequence without any network access.

The `exp07_llm*` files are the live Gemini runs of `experiments/exp07_llm.py`, with one
JSON line per model turn. `tests/test_llm_proposer.py` uses a scripted transport and
writes to temporary directories, not here.
