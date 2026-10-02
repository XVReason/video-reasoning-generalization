# Edited first frames

This pipeline produces the edited first frames of the visual-shift split (paper Section 2.2 and
Appendix F) for VIPER (309 items), Gen-ViRe (72), V-ReasonBench (193, six VLM-scored tasks) and
VideoThinkBench (310, eyeballing and visual puzzles). The released images are in
[`Zane-QIU/XVReason-VisualShift`](https://huggingface.co/datasets/Zane-QIU/XVReason-VisualShift)
(`edited_first_frames/`).

Each first frame is moved into a genuinely real-world scene while the task and its answer stay the
same: a ball sketch over three bins becomes steel chutes and metal bins in a factory, tic-tac-toe
becomes cinnamon sticks and cookies on a floured board, a maze becomes a garden hedge maze.

| Step | Script | |
|---|---|---|
| 1 | `edit.py` | per item: a VLM (gemini-3.8-flash) decides whether the item should be edited at all, brainstorms real-world scenes and writes the edit; Nano Banana (gemini-3.1-flash-image-preview) applies it to the original frame; a second VLM pass accepts the result only if the task logic is intact and the image is a convincing real-world scene (domain shift >= 4/5), otherwise its feedback goes back to the writer (up to three attempts) |
| 2 | `export.py` | writes `index.csv` and the images in the Hub layout |

An item is not edited, and keeps the benchmark's own first frame (`source = original` in `index.csv`),
when the image is made only of digits or text (math, code, sudoku, multiple-choice pages), is already
a photograph, or when no edit passed verification. Position-critical items -- VideoThinkBench
geometric constructions and colour puzzles, where the exact positions or hues are the answer -- are
also checked on a 50/50 overlay of the original and the edit, and their candidate letters must stay
legible.

`items.py` reads the items from `bench/manifests/<bench>.json` and keeps those in
`bench/ids/visual_shift/<bench>.txt`, with a per-task rule (`free`, `scene`, `construction`,
`colorpuzzle`, `page`) that tells the writer what must not move.

## Running

```bash
python bench/prepare.py viper --src data/VIPER             # -> bench/manifests/viper.json
export GEMINI_API_KEYS=key1,key2                           # Google AI Studio
bash code/visual_shift/edit_first_frames/run.sh viper      # -> data/XVReason-VisualShift-local/edited_first_frames/viper
python bench/prepare.py viper --src data/VIPER --visual_shift data/XVReason-VisualShift-local/edited_first_frames/viper
```

Optionally pass reference images of edits you like with `VISUAL_SHIFT_REFS=a.png,b.png`; they are
shown to the writer next to the descriptions in `edit.py`. Every step resumes from its own output, so
a run can be restarted at any point.
