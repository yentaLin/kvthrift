# Traces

`wildchat_gaps.json`: gaps between an assistant reply and the next user message in WildChat
(`allenai/WildChat`, one parquet shard), in seconds, split by conversation into two halves:

| key | gaps | n_ended | used for |
|---|---|---|---|
| `fit` | 55,949 | 29,929 | fitting |
| `eval` | 56,612 | 29,928 | think times of the WildChat replay (x `--think-scale`, clipped to `--think-min-s`..`--think-max-s`) and KVThrift's chat return model |

`n_ended` counts conversations whose last turn ends the conversation (they never return). The file
holds only derived timing numbers, no conversation text. Source: WildChat (Zhao et al., 2024); see its
license on Hugging Face.

`benchmarks/pressure/llm_load.py` reads this file by default; `WILDCHAT_GAPS` overrides the path.
