# Explainable Machine Learning for Air Quality Analysis and RSPM Estimation in India

This repository contains my capstone project for AAI-590, Master of Science in Applied Artificial Intelligence (University of San Diego). In this project I estimate the daily concentration of respirable suspended particulate matter (RSPM, PM10) at air-quality monitoring stations in India, using the India Air Quality Data from Kaggle (Central Pollution Control Board). I compare six models (a median baseline, Ridge Regression, Random Forest, XGBoost, a feed-forward neural network and an entity-embedding neural network) and explain the best model with SHAP.

*Project Status: Completed*

This project is a part of the AAI-590 Capstone course in the Applied Artificial Intelligence Program at the University of San Diego (USD).

## Contributor

* Sharon Karabel (individual project)

## Methods Used

* Machine Learning
* Deep Learning (entity embeddings for categorical data)
* Explainable AI (SHAP)
* Data Cleaning and Manipulation
* Exploratory Data Analysis and Data Visualization
* Time-based (chronological) model validation

## Technologies

* Python (Kaggle Notebook, GPU T4)
* pandas, NumPy, SciPy
* scikit-learn, XGBoost
* TensorFlow / Keras
* SHAP
* Matplotlib, Seaborn
* HTML, JavaScript and Plotly (dashboard), hosted on GitHub Pages

## Project Description

The dataset is the India Air Quality Data from Kaggle, collected by India's Central Pollution Control Board. It has 435,742 daily air samples from 304 cities in 37 states and union territories. After cleaning, I used 395,029 records from 2003 to 2015. The target is RSPM (PM10), and the inputs are SO2, NO2, state, city, area type, year and month.

My questions were: how accurately can a station's daily PM10 be estimated from the gases measured alongside it, its location and the season, and what drives the predictions? My hypothesis was that non-linear models would clearly beat a linear model and a simple baseline. I trained on 2003–2012, tuned on 2013–2014 and tested once on 2015. The tuned XGBoost model and the entity-embedding neural network performed best (test MAE about 32.5 µg/m³, R² about 0.45). The main challenges were missing values, inconsistent labels, extreme readings, and under-prediction of the most polluted days, which depend on weather data that the dataset does not include.

* **Dashboard:** https://sharonkarabel30.github.io/Capstone-Project---Explainable-ML-for-Air-Quality-Analysis-and-RSPM-Estimation-in-India-/Air_pollution_Dashboard.html

Below I have listed every file in this repository and what each one contains.

## Files in this repository

| File | What it contains |
|---|---|
| `README.md` | This file. It explains what is in my repository. |
| `LICENSE` | The license for this project. |
| `SharonKarabel_Capstone_final_Project.ipynb` | My complete project notebook, which I ran on Kaggle. It covers data cleaning, exploratory data analysis, model and pipeline design, model training, model optimization, model analysis and discussion, and the final test evaluation. |
| `SharonKarabel_Capstone_final_Project.html` | The same notebook, with all outputs, exported as an HTML page. |
| `SharonKarabel_Capstone_final_Project.pdf` | The same notebook, with all outputs, exported as a PDF. |
| `Air_pollution_Dashboard.html` | An interactive web page where I present my data, my model results and live predictions from my two final models. |
| `preprocessor.joblib` | My fitted preprocessing pipeline (filling missing values, scaling and one-hot encoding). |
| `xgboost_rspm.json` | My tuned XGBoost model. |
| `embedding_nn_rspm.keras` | My tuned entity-embedding neural network, saved in Keras format. |
| `nn_weights.npz` | The weights of the same neural network, saved as NumPy arrays. |
| `nn_metadata.json` | The settings my neural network needs to prepare its inputs: category IDs, scaling values and limits. |
| `test_results.csv` | The final results of all my models on the 2015 test data. |
| `validation_results.csv` | The results of all my models on the 2013–2014 validation data. |
| `tuning_ridge.csv` | My hyperparameter tuning results for Ridge Regression. |
| `tuning_xgboost.csv` | My hyperparameter tuning results for XGBoost. |
| `tuning_neural_network.csv` | My hyperparameter tuning results for the neural network. |
| `shap_importance.csv` | The most important features of my XGBoost model, measured with SHAP. |

## Where each project element is in the notebook

| Project element | Notebook section |
|---|---|
| Data Cleaning | Sections 1–3 |
| Exploratory Data Analysis | Section 4 |
| Model / Pipeline Design and Building | Section 5 |
| Model Training | Sections 6 (traditional models) and 7 (neural networks) |
| Model Optimization | Section 8 |
| Model / Pipeline Analysis and Discussion | Sections 9–11 (model comparison, SHAP, error analysis and final 2015 test) |
| Model export for the dashboard | Section 12 |

## How to run the notebook

1. Open the notebook on Kaggle.
2. Add the dataset *India Air Quality Data* (`shrutibhargava94/india-air-quality-data`) through **Add Input**.
3. Optionally switch the accelerator to **GPU T4** to speed up the neural-network sections (the notebook also runs on CPU).
4. Run all cells from top to bottom. The exported models and tables are saved in `dashboard_assets.zip` in the Kaggle output panel.

## Data source

The original dataset is not stored in this repository. My notebook reads it directly from Kaggle: *India Air Quality Data* (`shrutibhargava94/india-air-quality-data`).

## Note on the dashboard

I first tried to deploy the dashboard with Streamlit and Hugging Face Spaces but ran into deployment issues with both. To get a working version, I used an AI tool to help build the dashboard as a single self-contained HTML page. It uses the models and data I trained and exported in the notebook (Section 12), and both models run directly in the browser without a server.

## License

This project is licensed under the Apache License 2.0. See the LICENSE file for details.

## Acknowledgments

I would like to thank my professor, Mr.Zahid Wani, faculty of the MS in Applied Artificial Intelligence program at the University of San Diego for his guidance and feedback throughout this project. I also thank the Central Pollution Control Board of India and the Kaggle contributor who made the India Air Quality Data publicly available.
