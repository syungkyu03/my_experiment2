# Phase 1

Run from the experiment directory on the server with the existing DINOv3 environment.
Requires torch, transformers, huggingface_hub, pillow, numpy, scipy, pandas,
scikit-learn, matplotlib and python-dotenv.

    mkdir -p outputs
    nohup bash run_phase1.sh > outputs/phase1.log 2>&1 &

The script pins physical GPU 0, runs a smoke test, extracts 100,000 images,
then analyzes the 40,000-image exploration split. Restart with the same
command after interruption; existing feature shards are checked and reused.
Do not run two copies simultaneously. Inspect outputs/phase1.log for errors.

After reviewing exploration and fixing hypotheses/score directions, run:

    CUDA_VISIBLE_DEVICES=0 python analysis.py --output outputs/phase1 --split validation

Validation is independent and uses the same metrics and raw AUROC direction.
The 60,000 validation images are already cached. Both splits have their own
per-image CSV, summaries, matrices, and figures by generator and pooled.
Bootstrap CIs are stratified by label. Shuffle summaries are calculated
within generator and label; they preserve the depth-specific marginals.
The full shuffle is computationally substantial. Use --shuffle 0 only
for a quick analysis check. The default is 100 repeats.

The outputs include raw CLS shards (~9.54 GiB), normalized update memory
maps (~8.77 GiB across both splits), and spectral/error/Gram matrices
for six representations. Reserve at least 35 GiB plus the model cache.
The default batch size is 8, using FP32. If smoke fails with CUDA OOM,
use a smaller batch in both extraction commands before starting the full run.
Existing caches require the original batch size.

