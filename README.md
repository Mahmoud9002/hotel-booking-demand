# CSE382 — Hotel Booking Demand Prediction

## Run the booking GUI

From the repository root in a Python 3.12 virtual environment, run the following.

```bash
python -m pip install -r requirements-gui.txt
python -m src.gui prepare
python -m src.gui check
python -m src.gui
```

Open [City Hotel](http://127.0.0.1:5082/) to change a booking, see live rate and cancellation estimates, and inspect the dataset, tuning results and cluster profiles. Preparation only builds missing pipelines. See the [GUI guide](GUI.md) for the local demo.

## Reproduce Ward clustering

The [Ward analysis](AGGLOMERATIVE.md) compares the two-group baseline, the previous seven groups and the selected ten groups. GridSearchCV evaluates a single reassignment at each cut from 2 through 15. The GUI reads the committed results directly.

```bash
python -m src.Clustering.agglomerative train
python -m src.Clustering.agglomerative trace --row 57682
python -m unittest discover -s tests -p 'test_agglomerative.py' -v
```

## Reproduce Logistic Regression

After installing the dependencies above, run the baseline and tuned experiments on original, PCA and LDA features.

```bash
python -m src.Classification.logistic_regression
python -m unittest discover -s tests -p 'test_logistic_regression.py' -v
```

See the [results and leakage audit](LOGISTIC_REGRESSION.md) or open **Models** in the GUI. The live forecast uses the team's tuned XGBoost classifier.

## 1. Project Overview

This project develops an end-to-end machine learning system using the City Hotel (H2) booking dataset. The project explores hotel booking data and applies machine learning to regression, classification, and clustering tasks.

### Objectives

- **Regression:** Predict the Average Daily Rate (ADR) of a booking.
- **Classification:** Predict whether a booking will be canceled (`IsCanceled`).
- **Clustering:** Discover groups of similar hotel bookings.
- Compare machine learning models and evaluate their performance.
- Apply preprocessing, feature selection, and dimensionality reduction.
- Develop a usable application for making predictions and viewing results.

## 2. Dataset

- **Dataset:** Hotel Booking Demand — City Hotel (H2)
- **File:** `H2.csv`
- **Number of bookings:** 79,330
- **Number of source variables:** 31

**Download the dataset from:**
https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

The downloaded file is inside the `data/` directory.

**GitHub Repo Link**: https://github.com/Mahmoud9002/hotel-booking-demand.git

## 3. Technologies

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib
- Git and GitHub

Additional libraries may be added as the project develops.


## 4. Reproducibility

The project will use documented preprocessing procedures, fixed random seeds where applicable, and version-controlled source code. The repository will contain instructions for reproducing the experiments.


Name                         GitHub Username
Mahmoud Mohamed               Mahmoud9002
---------------------------------------------
Omar Momen                    crazycin
---------------------------------------------
Ali el nahrawy                Alielnahrawy
---------------------------------------------
Philopatir Charif             philopatircherifwillam-13
---------------------------------------------
Kamal Fawzy                   okasha606
---------------------------------------------
Hosny Lashin                  HosnyLashin
