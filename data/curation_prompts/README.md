# Curation prompts of VGGSound-Counterfactual

These are the MLLM prompts used to curate the [benchmark](../README.md). Fields in braces are placeholders:
`{sample_id}` is the video identifier, and `{caption}` or `{source_caption}` is the source caption.
The target selection step has two more placeholders, described below.

| Step | Model and input | Files |
|---|---|---|
| Stage 1, silent video | Gemini 3.5 Flash; silent video at 4 fps | `stage1_video_system.txt`, `stage1_video_user.txt`, `stage1_video_schema.json` |
| Stage 1, audio only | Qwen3-Omni-30B-A3B-Instruct; first audio stream as mono 16-kHz PCM; greedy decoding | `stage1_audio.txt` |
| Stage 2, joint audio and video | Gemini 3.5 Flash; original clip with audio, video at 4 fps | `stage2_joint_system.txt`, `stage2_joint_user.txt`, `stage2_joint_schema.json` |
| Temporal labels and target selection | Gemini 3.5 Flash; clip audio as mono 16-kHz PCM; temperature 0 | `target_selection.txt`, `target_selection_examples.json`, `target_selection_schema.json`, `vocabulary.json` |

Every Gemini call uses the medium thinking level and a JSON response schema. Stage 0 uses deterministic
rules without a prompt.

Decision rules:

- **Stage 1, silent video.** A clip is rejected when any structural flag is `yes` or any validity criterion
  is `no`. It goes to human review when any answer is `uncertain`.
- **Stage 1, audio only.** Any `no` rejects the clip, and any `uncertain` sends it to human review.
- **Stage 2.** `yes` keeps the clip provisionally. `no` and `uncertain` send it to human review.
- **Target selection.** `{examples}` holds the three records of `target_selection_examples.json`, and
  `{vocabulary}` holds the 309 VGGSound captions of `vocabulary.json`. A validator rejects outputs that repeat
  the source caption, duplicate a target, leave the vocabulary, or do not return ten targets.
  A retry after an invalid output appends one line that limits every target reason to eight English words.
