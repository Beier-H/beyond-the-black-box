# Beyond the Black Box

A project-based machine learning curriculum that connects mathematical foundations, hands-on programming, and reproducible experiments. The goal is to understand why a method works, not merely how to call a library.

## Lab 01 — LLM Content Safety & Robustness

Build and evaluate a text safety classifier using NVIDIA's [Aegis AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0). Start with statistical machine learning before moving into pretrained Transformers, fine-tuning and robustness evaluation.

| Module | Read notebook | Run in Google Colab |
| --- | --- | --- |
| 1 · Dataset engineering | [Notebook](notebooks/01_dataset_exploration.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/01_dataset_exploration.ipynb) |
| 2 · Statistical ML baseline | [Notebook](notebooks/02_statistical_ml_baseline.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/02_statistical_ml_baseline.ipynb) |
| 3 · Inside the Transformer | [Notebook](notebooks/03_inside_the_transformer.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/03_inside_the_transformer.ipynb) |

## Learn by doing

1. Read the motivation and mathematical explanation.
2. Run the toy examples to understand the implementation.
3. Run the real dataset experiment in a CPU Colab runtime.
4. Complete the exercises and document your own results.

The notebooks are independently runnable and contain setup cells. Actual results are computed during execution, not provided as fabricated performance claims. The real dataset can contain sensitive or disturbing material; the notebooks do not print or distribute raw records.

## Curriculum roadmap

- [x] Dataset engineering
- [x] Statistical ML baseline
- [x] Inside the Transformer
- [ ] Train a safety classifier
- [ ] Parameter-efficient fine-tuning with LoRA
- [ ] Evaluation and threshold optimization
- [ ] Robustness and fairness experiments
- [ ] Research report

## Tutorial website

This repository also contains the static tutorial pages (`index.html`, `baseline.html`, and `transformer.html`) and the notebooks they render. To preview the full tutorial site locally, clone the repository, run `python -m http.server 8000` from the root, and open `http://localhost:8000`.

To publish the static site using GitHub Pages, go to **Settings → Pages**, choose **Deploy from a branch**, select **main** and **/(root)**, then Save. The public GitHub notebook links above work independently of Pages.

## Research scope

This project initially evaluates binary prompt safety classifiers, not the safety of an entire generative LLM or a production guardrail. The dataset's annotations represent a particular policy and sampling process. Results should not be interpreted as universal safety guarantees.

Independent educational project; not affiliated with NVIDIA, PyTorch, Hugging Face, or Google.
