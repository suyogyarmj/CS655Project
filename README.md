# NYC DOT 311 Complaint Closure Prediction

CS655 – Machine Learning | Monroe University

## Project overview

This project compares machine learning models for predicting whether an NYC Department of Transportation (DOT) 311 complaint will be administratively closed within 48 hours. The goal is to determine whether more complex models offer a meaningful improvement over logistic regression.

## Dataset

Source: [NYC Open Data – 311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9).

The original extract contains 30,000 DOT requests collected in date order from January 1 to February 21, 2025. After excluding requests that were not closed or had missing or negative closure times, 29,305 records remained. The target is 1 for closure within 48 hours and 0 otherwise.

To download the extract, run the following command in Terminal from the project directory:

```bash
curl --fail --location --get 'https://data.cityofnewyork.us/resource/erm2-nwe9.csv' \
  --data-urlencode 'agency=DOT' \
  --data-urlencode '$limit=30000' \
  --data-urlencode "\$where=created_date >= '2025-01-01T00:00:00' AND created_date < '2026-01-01T00:00:00'" \
  --data-urlencode '$order=created_date,unique_key' \
  --output NYC_DOT_311.csv
```

The public dataset can change over time. Use the original local CSV snapshot for exact data reproduction. The raw CSV contains address information and should not be committed to the public repository.

## Models and methodology

- Majority-class baseline
- Logistic Regression
- Random Forest
- XGBoost
- Multilayer Perceptron (MLP)

The data is split in chronological order: 70% training, 15% validation and 15% testing. Categorical features are one-hot encoded and numerical features are standardized using preprocessing fitted on training data only. The experiment uses fixed hyperparameters, a random seed of 42 and a probability threshold of 0.5.

## How to run

Open Terminal in the project directory. Python 3.13 was used for the local reproduction on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py NYC_DOT_311.csv
```

The CSV must be available in the project directory. On macOS, if XGBoost reports a missing OpenMP library, installing `libomp` with Homebrew may resolve the issue.

## Output files

| File | Description |
| --- | --- |
| `metrics.csv` | Accuracy, precision, recall, F1, ROC-AUC, log loss and confusion matrix counts for each split |
| `summary.json` | Dataset statistics, class counts and split sizes |
| `figures/duration.png` | Distribution of complaint closure times |
| `figures/roc.png` | ROC curves for the test set |
| `main.tex` | LaTeX report source, if included |

Running the experiment overwrites the generated results and figures. Results may vary slightly across package versions and computing environments.

## Limitations

The dataset covers a short winter period and includes only closed complaints with valid closure times. Administrative closure does not necessarily indicate physical repair. Hyperparameters are fixed rather than selected through cross-validation, and the MLP reached its 35-iteration limit before convergence. The experiment is organized in a single Python script.

## Report compilation

If LaTeX is installed, compile `main.tex` twice with `pdflatex main.tex`, or use `tinytex::latexmk("main.tex")` in RStudio. Keep the `figures` folder next to the LaTeX source.
