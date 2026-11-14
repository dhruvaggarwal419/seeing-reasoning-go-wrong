# Seeing Reasoning Go Wrong: code, data and results

Code, data and saved results for the paper *Seeing Reasoning Go Wrong: Early Warning, Rollback and Free Step Checks for Chain-of-Thought Reasoning* (Aggarwal and Kumar, submitted to JMLR).

## Folders
- `code/` experiment code. `fb_core.py` has the tasks, exact graphs G* and scoring. `fb_monitor.py` and `fb_xmon.py` are the early-warning probe. `fb_math.py` is the ledger and the free checker. `fb_rollback.py`, `fb_probroll.py`, `fb_reverse*.py` are the rollback studies. `fb_hybrid.py`, `fb_cds.py`, `fb_chr*.py` are the answer-selection methods. `fb_prm.py` is the PRM baseline. `*_pipeline.py` are the job queues. `src/` holds the problem generators.
- `analysis/` scripts that read the saved results and write every table, figure and number macro of the paper.
- `results/` small summary files (json) of every run behind the tables, one folder per run.
- `data/` GraphWord and the public maths sets in the common format used by the code.
- `bench/` the exact-graph benchmark (6 families, seeds 10000 to 10013, gzip jsonl; each record has the prompt, answer and full graph).
- `paper/` LaTeX source, figures and PDF of the main paper (35 pages, tables and details included).

## Notes
- Paths in the code use `/workspace/faithboost/...` (the compute server). Change `R` at the top of a script to your own folder.
- Large hidden-state files and raw model texts are not included because of size. They can be regenerated with the pipelines.
- Public maths sets in `data/real` follow the licences of their original releases (GSM8K, SVAMP, ASDiv, GSM-Hard).
- Models: Qwen3-4B, Qwen3-8B, Qwen2.5-7B-Instruct, Phi-3.5-mini-instruct, Yi-1.5-9B-Chat, Mistral-7B-Instruct-v0.3, and the PRM Qwen2.5-Math-PRM-7B, all from the Hugging Face hub.
- No licence file is added yet. Add one before making the repository public.
