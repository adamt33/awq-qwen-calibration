# Testing AWQ with 8 and 20 Scale Settings on Two Qwen2.5 Models

**Adam Tabaja · Advanced LLM final project**

How much calibration time can we save by trying eight AWQ scale settings instead of twenty? I tested the two searches on Qwen2.5-1.5B and Qwen2.5-3B using four-bit weights. Each comparison started from the same original model and used the same WikiText passages for both searches. The three calibration draws used seeds 42, 123 and 456.

| Model | Active calibration: 20 → 8 | Mean time saved | Largest allowed increase in perplexity | PIQA accuracy difference, fixed 8 minus full 20 |
|---|---:|---:|---|---|
| Qwen2.5-1.5B | 11.21 → 6.07 min | 45.89% | 1%; met on both text sets for every seed | −0.145 pp [−0.762, +0.453] |
| Qwen2.5-3B | 20.76 → 11.16 min | 46.26% | 1%; met on both text sets for every seed | +0.036 pp [−0.508, +0.580] |

Times are means on a Tesla T4. Percentage savings were calculated within each seed, then averaged. PIQA uses answer-length normalization; brackets show paired 95% intervals over questions. Neither interval establishes that the searches differ in accuracy or that they are equivalent. We measured calibration time, not generation speed.

## Check the numbers without a GPU

Download the source, open a terminal in the folder containing this README and run:

~~~sh
python tools/review_results.py
~~~

No packages, model downloads or account are needed for this command. It verifies the saved result-file checksums and recomputes the 1.5B time and perplexity summaries from individual runs. For 3B, it checks the arithmetic of the original console output. It does **not** recompute the PIQA intervals from individual predictions.

## Where the paper's numbers come from

| Paper item | Results | Code |
|---|---|---|
| Table 1: FP16, RTN, AWQ and GPTQ | [Matched methods](results/gptq_vs_awq.json) | [Three-seed comparison](notebooks/Qwen_GPTQ_AWQ_Final_Three_Seeds.ipynb) |
| Table 2: scaling and clipping separately | [Component ablation](results/component_ablation.json) | [Ablation notebook](notebooks/AWQ_Component_Ablation_Repeats.ipynb) |
| Figure 2: WikiText, mixed and biomedical calibration | [Single-domain](results/calibration_domains.json), [50/50 mixture](results/mixed_calibration.json), [PIQA scores](results/piqa_calibration_domains.json), [paired differences](results/piqa_paired_questions.json) | [Calibration scripts](src/calibration_study/), [paired PIQA analysis](notebooks/AWQ_PIQA_Paired_Analysis.ipynb) |
| Table 3: 1.5B calibration time and perplexity | [Full report with individual runs](results/search_budget.json) | [20, fixed 8 and adaptive 8](notebooks/AWQ_Scale_Search_20_vs_8_Three_Seeds.ipynb) |
| Figure 3: 1.5B PIQA for fixed 8 versus 20 | [Console results and seed win/loss counts](results/piqa_search_budget_console.json) | [Matched PIQA](notebooks/AWQ_Fixed8_vs_Full20_PIQA.ipynb) |
| Table 4: 3B calibration time, perplexity and PIQA | [Completed console results](results/qwen_3b_search_budget_console.json) | [3B notebook](notebooks/Qwen3B_Search_Budget_20_vs_8.ipynb), [3B code](experiments/qwen3b/src/) |

Files named `*_console.json` record numbers as printed by the completed Colab runs. They are rounded transcriptions, not renamed original reports. The older [3B FP16/RTN/AWQ comparison](results/qwen_3b.json) is a different experiment; its AWQ row is **not** the timing baseline for Table 4.

View [Figure 2: calibration text](figures/figure2_calibration.png) and [Figure 3: PIQA differences](figures/figure3_piqa.png). To redraw them from the saved reports, install Matplotlib 3.6 or later and run `python tools/plot_figures.py`.

## Run an experiment

- [Reproduction guide](docs/reproduce.md): input files, setup, exact commands and which steps need a T4.
- [Paper appendix](paper/AWQ_Reproducibility_Appendix.docx): models, datasets, scale grids, PIQA prompt, uncertainty and timing.
- [Core implementation](src/awq_seed42/awq_qwen_runner.py): channel scaling and group-wise clipping for Qwen. For quality evaluation, quantized weights are reconstructed in FP16. [Packed-weight storage](src/awq_seed42/packed_storage_v1/packed_int4_runner.py) was tested separately.

Additional studies: [HellaSwag](results/hellaswag.json), [PubMedQA answer accuracy](results/pubmedqa_task.json), [mixed-domain scale selection](results/mixed_scale_objectives.json) and [packed storage](results/packed_storage.json). PubMedQA question-answering accuracy is separate from perplexity on the article text.

## Sources

The AWQ procedure follows [Lin et al.](https://arxiv.org/abs/2306.00978) and the [MIT Han Lab implementation at the revision used](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61). The [upstream notice](notices/llm-awq-LICENSE.txt) is retained. The GPTQ comparison follows [Frantar et al.](https://arxiv.org/abs/2210.17323). The PIQA scorer follows the prompt and accuracy conventions of the [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520), but is implemented in this project. AI tools assisted with project code and documentation. Measurements come from the recorded experiments.
