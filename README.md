# Beyond the Black Box

A project-based machine learning curriculum that connects mathematical foundations, hands-on programming, and reproducible experiments. The goal is to understand why a method works, not merely how to call a library.

## Lab 01 — LLM Content Safety & Robustness

Build and evaluate a text safety classifier using NVIDIA's [Aegis AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0). Start with statistical machine learning before moving into pretrained Transformers, fine-tuning and robustness evaluation.

| Module | Read notebook | Run in Google Colab |
| --- | --- | --- |
| 1 · Dataset engineering | [Notebook](notebooks/01_dataset_exploration.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/01_dataset_exploration.ipynb) |
| 2 · Statistical ML baseline | [Notebook](notebooks/02_statistical_ml_baseline.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/02_statistical_ml_baseline.ipynb) |
| 3 · Inside the Transformer | [Notebook](notebooks/03_inside_the_transformer.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/03_inside_the_transformer.ipynb) |
| 4 · Train a safety classifier | [Notebook](notebooks/04_train_safety_classifier.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/04_train_safety_classifier.ipynb) |
| 5 · Parameter-efficient fine-tuning | [Notebook](notebooks/05_parameter_efficient_finetuning.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/05_parameter_efficient_finetuning.ipynb) |
| 6 · Evaluation and threshold optimization | [Notebook](notebooks/06_evaluation_thresholds.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/06_evaluation_thresholds.ipynb) |
| 7 · Robustness and fairness | [Notebook](notebooks/07_robustness_fairness.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/07_robustness_fairness.ipynb) |
| 8 · End-to-end project & research report | [Notebook](notebooks/08_end_to_end_project.ipynb) | [Open in Colab](https://colab.research.google.com/github/Beier-H/beyond-the-black-box/blob/main/notebooks/08_end_to_end_project.ipynb) |

## Learn by doing

1. Read the motivation and mathematical explanation.
2. Run the toy examples to understand the implementation.
3. Run the real dataset experiment in Colab (a GPU is recommended for Modules 4–8).
4. Complete the exercises and document your own results.

The notebooks contain setup cells; Modules 4–7 share a readable project implementation and can rebuild missing checkpoints. Module 8 includes the entire code and can run independently. Actual results are computed during execution, not provided as fabricated performance claims. The real dataset can contain sensitive or disturbing material; the notebooks do not print or distribute raw records.

## Curriculum roadmap

- [x] Dataset engineering
- [x] Statistical ML baseline
- [x] Inside the Transformer
- [x] Train a safety classifier
- [x] Parameter-efficient fine-tuning
- [x] Evaluation and threshold optimization
- [x] Robustness and fairness
- [x] End-to-end project & research report

## Tutorial website

This repository also contains all eight static tutorial pages (`index.html`, `baseline.html`, and `transformer.html`) and the notebooks they render. To preview the full tutorial site locally, clone the repository, run `python -m http.server 8000` from the root, and open `http://localhost:8000`.

To publish the static site using GitHub Pages, go to **Settings → Pages**, choose **Deploy from a branch**, select **main** and **/(root)**, then Save. The public GitHub notebook links above work independently of Pages.

## Complete project

Run in Module 8 or use the [CLI runner](project/run_safety_lab.py). Install dependencies with python -m pip install -r project/requirements.txt, then run python project/run_safety_lab.py --profile smoke. Select tutorial or full for larger experiments. The full-profile final test requires --final-test. Checkpoints and aggregate reports stay in btbb_artifacts by default; do not commit raw data or private artifacts.

## Research scope

This project initially evaluates binary prompt safety classifiers, not the safety of an entire generative LLM or a production guardrail. The dataset's annotations represent a particular policy and sampling process. Results should not be interpreted as universal safety guarantees.

Independent educational project; not affiliated with NVIDIA, PyTorch, Hugging Face, or Google.
