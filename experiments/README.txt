Scale-aware DropGaussian (Large-first / Small-first)
===================================================
1. Copy setup_scale_dropout.py and train_scale_fern.sh into your
   DropGaussian_release/experiments/ directory.
2. Ensure experiments/variants/random.py is the verified Random
   baseline renderer.
3. In repo root, run:
   conda activate DropGaussian
   python experiments/setup_scale_dropout.py
   bash experiments/train_scale_fern.sh
4. Generated results:
   output/scale_compare/fern_scale_large_10000/
   output/scale_compare/fern_scale_small_10000/
5. Renderer backup/restore is automatic in the shell script.
   Do not launch another training job using the same renderer concurrently.
6. On exception, the shell's EXIT trap restores original renderer.
7. It uses a bounded score with lambda=0.5; mean probability
   is equal to original drop_rate (before numerical clipping).
8. This code has been syntax-checked but not GPU-trained in your WSL environment.
