# CNN Data Augmentation Study

**Investigating the impact of data augmentation on CNN generalization under limited training data**

An independent research portfolio project by Muhammad Hassan comparing a small convolutional neural network (CNN) trained on Fashion-MNIST with and without geometric augmentation.

## Key finding

Under the specific augmentation policy and six-epoch training budget used in this experiment, augmentation **reduced** held-out test accuracy and macro F1 at all three training fractions. The largest observed macro-F1 reduction occurred with 25% of the available training pool. This is a valid negative result, not evidence that augmentation is universally ineffective.

## Project resources

- [Executed Jupyter notebook](cnn_data_augmentation_study.ipynb)
- [Research report (PDF)](report/research_report.pdf)
- [Editable research report (Word)](report/research_report.docx)
- [Raw experiment results](results/experiment_results.csv), [training history](results/training_history.csv), and [paired effects](results/augmentation_effect.csv)
- [Experiment settings](results/experiment_settings.json)
- [Open the notebook in Google Colab](https://colab.research.google.com/github/mha55ann/cnn-data-augmentation-study/blob/main/cnn_data_augmentation_study.ipynb)

## Research question

Does simple geometric image augmentation improve held-out image classification when the amount of labeled training data is limited?

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) contains 28 × 28 grayscale images in 10 clothing categories.

| Partition | Images |
| --- | ---: |
| Official training split | 60,000 |
| Training pool | 54,000 |
| Validation | 6,000 |
| Official test split | 10,000 |

One fixed stratified split (seed 42) and nested, class-balanced training subsets were used. Each fraction had matched augmented and unaugmented conditions using the same original images.

## Methodology

- CNN: two convolutional layers (32 and 64 filters), ReLU and max pooling, a 128-unit dense layer, and 10 output logits; **421,642 trainable parameters**.
- Optimizer: Adam, learning rate 0.001, cross-entropy loss, batch size 128, six epochs.
- Control: tensor conversion and fixed normalization.
- Augmented condition: random rotation up to ±10°, translation up to 10% per axis, and horizontal flip with probability 0.5; transformations applied to training images only.
- Checkpoint selection: highest validation macro F1. The official test set was evaluated after all training configurations were fixed.
- Metrics: accuracy, macro F1, loss, training history and row-normalized confusion matrices.

![Original and augmented training examples](results/augmentation_examples.png)

## Results

All six configurations selected epoch 6. The table below uses the completed Colab outputs; percentage-point changes are augmented minus unaugmented, computed from unrounded metrics.

| Training fraction | Images | Control accuracy | Augmented accuracy | Δ Accuracy (pp) | Control macro F1 | Augmented macro F1 | Δ Macro F1 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 13,500 | 87.87% | 84.40% | −3.47 | 87.60% | 84.13% | −3.464 |
| 50% | 27,000 | 88.62% | 85.65% | −2.97 | 88.79% | 85.58% | −3.210 |
| 100% | 54,000 | 91.61% | 88.94% | −2.67 | 91.49% | 88.75% | −2.744 |

![Held-out test accuracy and macro F1 by paired condition](results/test_performance.png)

### Learning dynamics and errors

- The unaugmented condition had the higher validation macro F1 at every recorded epoch within each pair.
- All six runs selected their final epoch, so the six-epoch budget may not have captured convergence.
- At 25% training data, shirt, pullover and T-shirt/top were among the challenging classes. The paired confusion matrices show class-specific effects; bag recall was about 0.97 in both conditions.

![Validation macro F1 across epochs](results/validation_curves.png)

[View the confusion matrices](results/confusion_matrices_25_percent.png).

## Reproduce the experiment

Clone this repository, install a compatible Python environment, and run the notebook in Colab, Jupyter or VS Code with the Python and Jupyter extensions.

```bash
git clone https://github.com/mha55ann/cnn-data-augmentation-study.git
cd cnn-data-augmentation-study
python -m pip install -r requirements.txt
```

The recorded run used CPU, PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu, NumPy 2.4.6, pandas 2.2.3, and scikit-learn 1.6.1. For CPU/GPU-specific PyTorch wheels, use the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The requirements file records the known versions without forcing a hardware-specific PyTorch wheel; matplotlib was not version-recorded. Colab may already include the dependencies. Exact results may differ across hardware and software builds.

The full six-run training time recorded on CPU was about 34.6 minutes; a GPU can speed up a new run. The notebook downloads the dataset automatically and exports CSV, JSON, and PNG results.

### Validate existing results (no training needed)

```bash
python scripts/verify_results.py
```

This standard-library-only check validates the six result rows, all 36 epoch records, checkpoint selection, paired differences and presence of the eight exported result artifacts. It does not independently retrain the CNN.

## Repository structure

```text
cnn-data-augmentation-study/
├── cnn_data_augmentation_study.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   └── verify_results.py
├── results/
│   ├── experiment_settings.json
│   ├── experiment_results.csv
│   ├── training_history.csv
│   ├── augmentation_effect.csv
│   └── four PNG figures
└── report/
    ├── research_report.pdf
    └── research_report.docx
```

## Limitations and future work

This study used one CNN architecture, one augmentation policy, a single seed, one dataset and a six-epoch budget. No multi-seed statistical tests or uncertainty estimates were performed. At equal epochs, larger subsets also receive more optimizer updates. Future work should compare individual transformations, longer or matched training budgets, and repeated seeds using validation-only selection. These results are for this benchmark and do not establish effects on unrelated datasets.

## References

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747).
- Shorten, C., & Khoshgoftaar, T. M. (2019). [A survey on Image Data Augmentation for Deep Learning](https://doi.org/10.1186/s40537-019-0197-0).
- Paszke, A., et al. (2019). [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://papers.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html).
- Kingma, D. P., & Ba, J. (2014). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## Author

Muhammad Hassan

*This is an independent research portfolio project, not a peer-reviewed publication.*
