# Raman Spectroscopy-Powered CNN for Personalized Radiation Oncology

CMPE 401 — Self-defined project | University of British Columbia Okanagan | December 2026

## Project Objective

The aim of this project is to develop a convolutional neural network (CNN) that uses Raman spectra from blood plasma to predict whether a lung cancer patient will develop grade 2 or higher radiation pneumonitis (RP2+) following radiation treatment.

Radiation pneumonitis is a form of radiation-induced lung toxicity that can affect a patient's quality of life after treatment. Being able to identify patients at a higher risk of developing RP before treatment could help guide treatment decisions.

This project builds on previous work by Madelyn Kaban, who used Raman spectral features and patient characteristics to predict RP through statistical modelling. I wanted to investigate how a CNN would perform on this type of data and whether changes to the model architecture and training hyperparameters could improve classification performance.

## Dataset

The dataset was acquired and spectrally preprocessed as part of Kaban's research. Blood plasma samples were collected before radiation treatment, and patients were labelled according to their grade of RP following treatment. Patients with grade 1 RP were excluded to reduce ambiguity between the two classes.

The dataset consisted of 2,712 Raman spectra from 142 patients. Each spectrum contained 882 intensity values. The original clinical dataset and prepared data files are not included in this repository to protect patient privacy. The data preparation code is included to document the workflow.

| Dataset | Not RP2+ | RP2+ | Total patients |
| --- | ---: | ---: | ---: |
| Training | 51 | 48 | 99 |
| Validation | 7 | 7 | 14 |
| Test | 15 | 14 | 29 |
| Total | 73 | 69 | 142 |

The data were split at the patient level so that spectra from the same patient would not appear in multiple sets. Z-score standardization was performed using the mean and standard deviation at each Raman shift in the training set. The same values were then used to standardize the validation and test sets.

## Model Development

The CNN was adapted from the model developed by Du et al. for cancer classification using serum Raman spectroscopy. The first baseline had three convolutional blocks and showed substantial overfitting. A second baseline was developed using one convolutional block, along with changes to pooling and training hyperparameters. Further testing was done to select the final model configuration.

| Parameter | Baseline 1 | Baseline 2 | Final model |
| --- | ---: | ---: | ---: |
| Convolutional blocks | 3 | 1 | 1 |
| Filters per block | 8, 16, 32 | 8 | 48 |
| Kernel size | 5 | 5 | 95 |
| Max-pooling size | 2 | 8 | 6 |
| Learning rate | 0.001 | 0.0001 | 0.0001 |
| Batch size | 32 | 12 | 12 |
| Weight decay | 0 | 0.2 | 0.2 |
| Epochs | 70 | 70 | 70 |
| Trainable parameters | 31,634 | 1,826 | 18,818 |

All three models use batch normalization, ReLU activation, the Adam optimizer and cross-entropy loss. The final model consists of a 1D convolutional layer, batch normalization, ReLU activation, max pooling and a fully connected layer for binary classification.

During model development, training and validation loss curves, validation accuracy and confusion matrices were used to assess performance. The checkpoint with the lowest validation loss was saved for evaluation.

## Repository Structure

```text
.
├── Data and Data Prepaeration Code/
│   ├── prepare_raman_data.py
│   └── prepare_raman_data_no_standardization.py
├── Experimental Code and Results/
│   ├── Testing Data Standardisation and Patient Averaging/
│   └── Testing Model Perametrs/
├── Final Model Selection and Results/
│   ├── Modle training and testing.py
│   └── Results/
└── README.md
```

The experimental folders contain the code and results used to investigate different data preparation methods and model parameters. The final model folder contains the training and evaluation script for the selected configuration and the saved evaluation results. The clinical data, prepared data files and trained model checkpoint are not included.

## Usage Instructions

The code and saved evaluation results can be explored without access to the original data. Reproducing the training and test results requires authorized access to the clinical dataset (or an appropriately formatted equivalent dataset). The instructions below describe how the model was run.

### 1. Download the repository and install the libraries

Clone the repository or download it using **Code > Download ZIP** on GitHub. If downloading a ZIP, extract it before running the scripts.

The model was developed in Python using PyTorch. Install its required libraries from a terminal:

```bash
python -m pip install numpy torch matplotlib
```

The data preparation scripts may have additional dependencies; check their imports before running them. The training script automatically uses a CUDA-enabled GPU if available, otherwise it runs on the CPU.

### 2. Prepare the data

The data preparation scripts are in `Data and Data Prepaeration Code/`. To run them, an authorized copy of the original spectral CSV or a compatible dataset is required. The original CSV and prepared arrays are not provided. The final training script expects these two files:

| File | Contents |
| --- | --- |
| `patient_split.npz` | Training and validation spectra and labels (`X_train`, `y_train`, `X_val`, `y_val`) |
| `heldout_test.npz` | Test spectra and labels (`X_test`, `y_test`), with `patient_ids` used for patient-level evaluation |

With an authorized dataset, open `prepare_raman_data.py` and check that its input and output paths point to the correct locations on your computer. From the repository root, run:

```bash
cd "Data and Data Prepaeration Code"
python prepare_raman_data.py
```

The alternative script, `prepare_raman_data_no_standardization.py`, was used to investigate the effect of standardization. For the final model, use the standardized data.

Each spectrum is stored as a row of intensity values. Labels are encoded as `0` for Not RP2+ and `1` for RP2+. The training script uses the prepared arrays as saved; it does not standardize them again.

### 3. Configure the final model

Open `Final Model Selection and Results/Modle training and testing.py`.

Change the `DATA_FOLDER` variable near the top of the script to the folder containing `patient_split.npz` and `heldout_test.npz`. The original path is specific to my computer. For example, on Windows:

```python
DATA_FOLDER = Path(r"C:\path\to\prepared_data")
```

Replace the example path with the actual folder on your computer. Both `.npz` files need to be in this folder.

The final hyperparameters are already set in the script. If you want to experiment with different settings, change the values under `EDIT SETTINGS HERE`. The number of convolutional layers and filters is defined by `FILTERS` in the `DuSerumCNN1D` class.

Set `RUN_HELDOUT_TEST = False` when tuning the model and use `True` for final test evaluation. Test performance should not be used to select further hyperparameter adjustments.

### 4. Train and evaluate the model

From the repository root, run:

```bash
cd "Final Model Selection and Results"
python "Modle training and testing.py"
```

The script trains the CNN for 70 epochs, records training and validation performance, and saves the checkpoint with the lowest validation loss as `du_serum_cnn_best.pt`. If `RUN_HELDOUT_TEST` is enabled, it then evaluates that checkpoint using the test dataset. The checkpoint contains the trained weights and model configuration, but it is not included in this repository.

### 5. View the results

The existing final model results are in `Final Model Selection and Results/Results/`. New training runs create a timestamped folder inside `runs/`, beside the Python script.

The following aggregate evaluation files are available in the saved results folder: 

| File | Contents |
| --- | --- |
| `evaluation_summary.txt` | Summary of numerical test metrics |
| `evaluation_metrics.json` | Detailed test metrics |
| `class_metrics.csv` | Per-class precision, recall and F1 score |
| `test_confusion_matrix.csv` and `confusion_matrix.png` | Spectrum-level test confusion matrix |
| `roc_curve.csv` and `roc_curve.png` | Spectrum-level ROC curve and its data |
| `precision_recall_curve.csv` and `precision_recall_curve.png` | Spectrum-level precision–recall curve and its data |
| `probability_distribution.png` | Distribution of predicted RP2+ probabilities |
| `calibration_bins.csv` and `calibration_plot.png` | Binned calibration results |

A new training run also generates the following files locally (these are not necessarily included in the repository):

| File | Contents |
| --- | --- |
| `training_config.json` | Training configuration and parameter count |
| `training_history.csv` | Training and validation loss and accuracy for each epoch |
| `training_summary.json` | Results from the best checkpoint and final epoch |
| `learning_curves.png` | Training and validation loss and accuracy plots |
| `validation_confusion_matrix.png` | Validation confusion matrix |
| `du_serum_cnn_best.pt` | Saved model checkpoint |
| `test_diagnostics/evaluation_summary.txt` | Test evaluation metrics |
| `test_diagnostics/confusion_matrix.png` | Spectrum-level test confusion matrix |
| `test_diagnostics/roc_curve.png` | Spectrum-level ROC curve |
| `test_diagnostics/precision_recall_curve.png` | Spectrum-level precision–recall curve |
| `test_diagnostics/probability_distribution.png` | Predicted RP2+ probabilities for both classes |

When patient IDs are available, the script also saves `patient_predictions.csv` and includes patient IDs in `spectrum_predictions.csv`. These individual prediction files should be kept private unless their release has been explicitly approved. Patient-level predictions are made by averaging the predicted RP2+ probabilities across the spectra belonging to each patient and applying a threshold of 0.5.

## Results and Key Findings

The first baseline showed substantial overfitting, with training loss approaching zero while validation loss continued to increase. Overfitting was less severe in the second baseline following changes to the architecture and training settings, although it remained an issue.

The final CNN was evaluated on 522 spectra from 29 held-out patients.

| Metric | Spectrum level | Patient level |
| --- | ---: | ---: |
| Accuracy | 63.41% | 62.07% |
| Balanced accuracy | 63.30% | 62.62% |
| Sensitivity | 77.57% | 78.57% |
| Specificity | 49.03% | 46.67% |
| Precision | 60.71% | 57.89% |
| F1 score | 0.681 | 0.667 |
| ROC-AUC | 0.686 | — |
| Average precision | 0.692 | — |

ROC-AUC and average precision were calculated at the spectrum level only in the reported evaluation.

The model was better at identifying patients who developed RP2+ than those who did not. At the patient level, it correctly classified 11 of 14 RP2+ patients and 7 of 15 Not RP2+ patients. The probability distribution also showed substantial overlap between the two classes.

Kaban previously reported an AUC of 0.72 using Raman spectral features and logistic regression. The final CNN achieved a spectrum-level AUC of 0.686. A direct comparison would require the same evaluation level and comparable data splits.

## Limitations and Future Work

Although the model performed better than chance on the held-out dataset, its accuracy is not sufficient for clinical implementation. One of the main limitations is the number of independent patients available for training. Even though there are thousands of spectra, spectra from the same patient can be quite similar to one another.

A larger and more diverse dataset, potentially collected across multiple cancer centres, could help address overfitting. It would also be interesting to combine Raman spectral data with clinical and dosimetric information to see whether this improves classification performance.

This is a research project, not a clinical prediction tool.

## References

- Kaban, M. (2026). *Raman Spectroscopy of Plasma for Biomarker Quantification and Radiation Toxicity Prediction in Lung Cancer.* Master's thesis, University of British Columbia.
- Du, Y., Hu, L., Wu, G., Tang, Y., Cai, X., & Yin, L. (2023). *Diagnoses in multiple types of cancer based on serum Raman spectroscopy combined with a convolutional neural network: Gastric cancer, colon cancer, rectal cancer, lung cancer.* Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy, 298, 122743. https://doi.org/10.1016/j.saa.2023.122743
