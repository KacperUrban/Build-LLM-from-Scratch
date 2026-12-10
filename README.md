# Build-LLM-from-Scratch
This repo is a part of my study on LLMs based on great book from Sebastian Raschka "Build a Large Language Model (From Scratch)". I will upload all my code and experimantions into this repository. Code written from different chapter will be placed in each folder or different notebook. I will updated repo as things progress.

As a additionall folder was provided src, where I've developed useable code for pretraining models from scratch.

# Mlflow
Run mlflow server locally for tracking training:
```
mlflow server --port 5000
```

# Run pretraining on HF dataset
To run pretraining use script: src/pretraining.py. This script has a lot of parameters to setup during call. Please familiraze with it. All parameters you can find in the parse_args functions.

Additionally scripts enables running on few GPU using DDP (distributed data paralelism) approach. How can run it with below commmand:
```
torchrun --standalone --nproc_per_node=num_of_gpus src/pretrainer.py
```