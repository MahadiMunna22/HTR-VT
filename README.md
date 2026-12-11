# HTR-VT: Handwritten Text Recognition with Vision Transformer

Implementation of *"HTR-VT: Handwritten Text Recognition with Vision Transformer"* (Li, Chen, Tang & Shen,
**Pattern Recognition 2025**): a line-level handwriting recogniser built from a small CNN feature extractor, a
4-layer Vision Transformer and a CTC head. This repository reproduces the paper on IAM, READ2016 and LAM and
adds three follow-up studies (cross-dataset transfer, test-time robustness, reduced training data).

[[Paper]](https://www.sciencedirect.com/science/article/abs/pii/S0031320324007180)
[[arXiv]](https://arxiv.org/abs/2409.08573)
[[Project page]](https://yutingli0606.github.io/HTR-VT/)
[[Datasets]](https://drive.google.com/drive/folders/1lC54B_rz3s6xj3b-lEV7boYQ_eCEqci6?usp=sharing)
[[Original checkpoints]](https://drive.google.com/drive/folders/1mGX9Dk7RBY5BKbqHnxwsHtCnX-SuH363?usp=sharing)

<p align="center"><img src="docs/img/HTR-VT.png" width="500px" alt="HTR-VT architecture"></p>

## Repository layout

```
├── train.py            train a model
├── evaluate.py         CER / WER of a checkpoint on a benchmark split or on your own labelled lines
├── predict.py          transcribe line images (no labels needed)
├── htr_vt/             the library
│   ├── model.py          network (ResNet stem + ViT encoder + CTC head)
│   ├── data.py           dataset layout, image preprocessing, DataLoader
│   ├── augment.py        training augmentation
│   ├── ctc.py            text <-> CTC labels, greedy decoding
│   ├── metrics.py        CER, WER
│   ├── optim.py          SAM optimiser, weight EMA, LR schedule
│   └── inference.py      checkpoint loading, transcription, evaluation
├── experiments/        cross_dataset.py, robustness.py (studies beyond the paper)
├── scripts/            train.sh (train + test one model), reproduce.sh (everything), format_datasets.py
├── data/               split lists (*.ln) and charsets of IAM, READ2016, LAM; images go in data/*/lines/
├── examples/           two READ2016 line images to try predict.py on
├── report/             full write-up (report.pdf) and the code generating its figures
├── docs/               RESULTS.md (results and methods), PROJECT_REPORT.md, slides, paper
└── output/             created by the scripts: runs, checkpoints, evaluations (not tracked)
```

## Installation

One GPU is enough (we trained on a 12 GB RTX 3060; inference also runs on CPU).

```bash
conda env create -f environment.yaml     # exact tested environment: Python 3.8, PyTorch 1.13 (CUDA 11.6)
conda activate htr
# or, in any Python 3.8+ environment:  pip install -r requirements.txt
```

All commands below are run from the repository root.

## Data

Every dataset uses one layout, both the benchmarks and your own data:

```
data/iam/
├── train.ln  val.ln  test.ln      one image file name per line
├── charset.json                   characters of the trained model (only needed for the original checkpoints)
└── lines/
    ├── a01-000u-00.png            one line of handwriting
    └── a01-000u-00.txt            its transcription (UTF-8)
```

Split lists and charsets are in the repository; put the images and transcriptions in `data/<name>/lines/`.
The ready-made folders are on the [datasets drive](https://drive.google.com/drive/folders/1lC54B_rz3s6xj3b-lEV7boYQ_eCEqci6?usp=sharing).
To build them yourself:

| Benchmark | Folder | Source |
|---|---|---|
| IAM | `data/iam` | [FKI registration](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), then `python scripts/format_datasets.py iam`. We used the identical-split mirror [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) (see `docs/RESULTS.md`) |
| READ2016 | `data/read2016` | `wget https://zenodo.org/record/1164045/files/{Test-ICFHR-2016.tgz,Train-And-Val-ICFHR-2016.tgz} -P data/read2016`, then `python scripts/format_datasets.py read2016` |
| LAM | `data/LAM` | [AImageLab](https://aimagelab.ing.unimore.it/imagelab/page.asp?IdPage=46), line images and `.txt` files into `data/LAM/lines/` |

## Quick start

**Transcribe images.** Each image should contain one line of text, in any size and in colour or grey:

```bash
python predict.py my_line.png                                           # default: IAM model (English)
python predict.py examples/ --checkpoint output/read/best_CER.pth --charset READ
python predict.py my_lines/ --out transcriptions.tsv
```

**Evaluate on a benchmark test set:**

```bash
python evaluate.py --checkpoint output/iam/best_CER.pth --data IAM
```

**Train:**

```bash
python train.py --data IAM                         # paper settings, batch size 128 -> output/iam/
python train.py --data IAM --batch-size 32         # what we used on a 12 GB GPU
python train.py --data IAM --resume                # continue an interrupted run from output/iam/last.pth
```

A run writes `run.log`, `config.json`, TensorBoard logs (`tensorboard --logdir output`), `best_CER.pth`,
`best_WER.pth` and `last.pth` into `output/<name>/`. Validation runs every 1,000 iterations on the EMA weights.

## Evaluating on your own data

1. Put each line image next to a `.txt` file with the same name that holds its transcription:

   ```
   my_test/
   ├── page1_line01.png
   ├── page1_line01.txt
   ├── page1_line02.jpg
   └── page1_line02.txt
   ```

   (A dataset root with `test.ln` and `lines/`, as described above, works too.)

2. Run:

   ```bash
   python evaluate.py --checkpoint output/iam/best_CER.pth --data my_test --out results/my_test --html
   ```

   It prints a one-line summary, for example for the IAM test set:

   ```
   2915 lines  CER 5.18%  WER 16.37%  exact lines 30.9%
   ```

3. `results/my_test/` contains:
   - `metrics.json`: CER, WER, the share of exactly transcribed lines, and the OOV rate.
   - `predictions.tsv`: one row per line with reference, prediction and line CER, worst first.
   - `report.html`: each image shown next to its ground truth and the prediction.

About the metrics:

- **CER and WER are corpus-level:** total edit distance divided by total reference length, the same
  convention as the paper. For WER, punctuation marks count as separate words.
- **OOV rate:** the share of reference characters that the model can never output because they were not in
  its training charset. Those characters always count as errors, so a high OOV rate means the model's alphabet
  doesn't fit your data, rather than that the handwriting is hard.
- **Choosing a model:** pick the one closest to your script. IAM is modern English, READ2016 is early modern
  German, LAM is 19th-century Italian. Our cross-dataset study shows that CER is 9 to 20 times higher on
  handwriting from a different collection. For new material, fine-tuning or training on your own data
  (`python train.py --data my_dataset`) is the way to good accuracy.

Checkpoints written by `train.py` store their charset. The originally released checkpoints (and the ones in
`output/` from before this restructuring) do not. Pass the benchmark they were trained on, e.g. `--charset IAM`.

## Reproducing our results

```bash
bash scripts/train.sh READ                                  # train + test one model -> output/read/
bash scripts/reproduce.sh                                   # everything below, several days on one GPU
```

`reproduce.sh` trains and tests the three benchmark models and the three reduced-data LAM models, then runs
`python -m experiments.cross_dataset`, `python -m experiments.robustness`, the report figures and the report.
It skips runs that are already evaluated and resumes interrupted ones.

| Test set | Paper (batch 128): CER / WER | Ours (batch 32): CER / WER |
|---|---|---|
| IAM | 4.7 / 14.9 | 5.18 / 16.37 |
| READ2016 | 3.9 / 16.5 | 3.86 / 16.52 |
| LAM | 2.8 / 7.4 | 3.06 / 8.28 |

Methods, deviations, the follow-up studies and their results are in [docs/RESULTS.md](docs/RESULTS.md).
The full write-up is in [report/report.pdf](report/report.pdf).

## Citation

```bibtex
@article{li2025htr,
  title={HTR-VT: Handwritten text recognition with vision transformer},
  author={Li, Yuting and Chen, Dexiong and Tang, Tinglong and Shen, Xi},
  journal={Pattern Recognition},
  volume={158},
  pages={110967},
  year={2025},
  publisher={Elsevier}
}
```

## Acknowledgements

Built on the code of the paper's authors, which uses parts of
[VAN](https://github.com/FactoDeepLearning/VerticalAttentionOCR) and
[OrigamiNet](https://github.com/IntuitionMachines/OrigamiNet). Licensed under Apache 2.0 (see `LICENSE.txt`).
