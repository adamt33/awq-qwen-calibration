# Reproducing the comparisons

All paths below start at the repository root. Use `python tools/review_results.py` to inspect the published results on a CPU. Running inference again requires the original model weights and a GPU. The test reports use two fixed sets of text and the same 1,838 PIQA validation questions across calibration draws.

## Qwen2.5-3B: fixed 8 versus full 20

The Colab [notebook](../notebooks/Qwen3B_Search_Budget_20_vs_8.ipynb) and the five files in [experiments/qwen3b/src](../experiments/qwen3b/src/) contain the same study code. With the original project on Drive, open the notebook, select a Tesla T4 and keep **RUN_PIQA** enabled. It validates the data, weights, completed blocks and runtime before reusing saved progress.

For a new workspace on Linux or Colab, start from the repository root. Use a T4 runtime with CUDA-enabled PyTorch. The CPU preparation step needs `datasets` and `transformers`, plus PyTorch and NumPy; GPU runs also use `accelerate`, `safetensors`, `huggingface_hub` and `tqdm`. Keep a single software configuration for all six runs. Times from a new setup are a new measurement.

~~~sh
python -m pip install datasets transformers accelerate safetensors huggingface_hub numpy tqdm
python tools/prepare_3b_inputs.py --project /content/awq-run
python experiments/qwen3b/src/run_study.py core --project /content/awq-run
python experiments/qwen3b/src/run_study.py piqa --project /content/awq-run
python experiments/qwen3b/src/run_study.py report --project /content/awq-run
~~~

The first command lists the non-PyTorch packages for a fresh environment; it is not a historical lockfile. Install a compatible CUDA-enabled PyTorch build separately if the runtime does not supply it. Use persistent storage in place of `/content/awq-run` to keep runs across Colab sessions. Do not run the same workspace in two sessions at once.

Preparation downloads the pinned WikiText text, PubMedQA contexts and PIQA validation files, reconstructs the original token streams, and checks their hashes. It also restores the archived 3B baseline report used for the checkpoint identity check. The GPU runner downloads and checks the two 3B weight shards. Keep at least 6.2 GB just for the weights, plus space for the dataset cache and six block recipes. The official datasets and model weights are not redistributed here.

Results are written under `calibration_study/qwen25_3b_search_budget_v1` in the new workspace. `protocol.json` records the actual runtime. `comparison.json` contains the fresh measurements. To check the rounding of the **original** Colab report (not a rerun with new timings) against the public transcription:

~~~sh
python tools/review_3b.py --original /path/to/original/comparison.json
~~~

To run the included 3B reporting tests on Linux or macOS with NumPy installed:

~~~sh
python -m unittest discover -s experiments/qwen3b/tests
~~~

The tests use small synthetic inputs to exercise scoring, reporting, resume checks and refusal of incomplete results. They do not supply any numbers in the paper.

## Qwen2.5-1.5B: original Colab runs

1. Mount the original `MyDrive/AWQ_Final_Project` workspace. The historical notebooks read its verified FP16 weights and model configuration under `awq_seed42/packed_storage_v1/`, study scripts, saved tokens and earlier run records. For example, the timed comparison checks the checksum of the [component report](../results/component_ablation.json) and the exact FP16 weights before starting.
2. Run [the scale-search notebook](../notebooks/AWQ_Scale_Search_20_vs_8_Three_Seeds.ipynb) to generate full 20, fixed 8 and adaptive 8 for each seed, their timings and their perplexities. Search-only time and total active calibration time are separate fields.
3. Run [the PIQA notebook](../notebooks/AWQ_Fixed8_vs_Full20_PIQA.ipynb) to evaluate the full and fixed searches. The study did not run adaptive 8 on PIQA. The original per-question predictions live in the Drive workspace. The published [console summary](../results/piqa_search_budget_console.json) includes the paired win/loss counts.

The 1.5B timing experiment used Python 3.13.16, PyTorch 2.14.1+cu130 and Transformers 5.22.1. The earlier matched method comparison used PyTorch 2.11.0+cu130 and Transformers 5.21.0. A clone alone does not reproduce the original 1.5B GPU workspace: model-weight archives, quantization recipes and per-question predictions are not included. The [paper tables](../README.md#where-the-papers-numbers-come-from) can be checked without them.

## Data, scoring and order

- [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3): training split for calibration, test split for perplexity. [PubMedQA](https://github.com/pubmedqa/pubmedqa/tree/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997): article contexts only for the language-model tests. [PIQA](https://yonatanbisk.com/piqa/): public validation files; each question has two possible solutions.
- The [six saved sampling manifests](../results/sampling_manifests/) contain the exact sequence indices and token hashes. Each WikiText or biomedical draw used 128 sequences of 512 tokens. The mixed condition took 64 from each source. Both searches used the same passages, pretrained checkpoint, W4A16 quantizer and clipping procedure within a seed.
- At 1.5B the search order was full/fixed/adaptive (42), fixed/adaptive/full (123) and adaptive/full/fixed (456). At 3B it was full/fixed (42 and 456) and fixed/full (123). Each model size had its own newly timed full-search reference.
- The primary PIQA outcome divides the answer log probability by the original answer's character count. The secondary outcome uses its raw log probability. The interval resamples questions, retaining both methods and all three calibration draws together; it does not estimate accuracy variation across new model families or calibration draws.
