# Customer churn prediction

[Streamlit app source](app.py) · [Model comparison notebook](customer_churn_prediction.ipynb)

Explore how a telecom customer's contract, services and billing details affect a churn classification. The app lets you compare eight saved classifiers on the same inputs.

![Logistic regression ROC curve from the notebook](docs/roc.png)

## Tech stack

Python 3.11, Streamlit, pandas, NumPy and scikit-learn. The exploratory notebook also uses XGBoost, Plotly, Matplotlib, Seaborn and missingno.

## Run the app

From a terminal with Python 3.11 installed, clone the repository and create an isolated environment.

```sh
git clone https://github.com/rajavel-prabakar/Customer_Chrun_Prediction.git
cd Customer_Chrun_Prediction
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following from the repository root.

```sh
python -m pip install streamlit pandas numpy scikit-learn==1.6.1
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Choose **Logistic Regression**, fill in the customer details and click **Predict Churn**. Switch to **Random Forest** and repeat with the same inputs to compare decisions.

The displayed accuracy is the selected model's score on the saved test set. It does not estimate the probability of churn for the individual customer.

## How the files fit together

| Input | Role |
| --- | --- |
| [Telco CSV](WA_Fn-UseC_-Telco-Customer-Churn.csv) | Supplies the available categories for form fields |
| `scaler.pkl` and model files | Transform numeric inputs and classify the customer |
| `test_data.pkl` | Provides the held-out examples used for scoring |

Run Streamlit from the repository root so the relative paths resolve. Only load trusted pickle files. The saved scaler and logistic regression model record scikit-learn 1.6.1.

## Explore the analysis

![Lower triangular correlation heatmap for the encoded customer features](docs/correlation.png)

The notebook factorizes categorical values for this chart. Numeric category codes have arbitrary order, so interpret their correlations cautiously.

Stop the app with Ctrl+C and run the following in the same environment.

```sh
python -m pip install jupyterlab matplotlib seaborn plotly missingno xgboost
python -m jupyterlab customer_churn_prediction.ipynb
```

The [notebook](customer_churn_prediction.ipynb) uses the root telecom CSV. The files under `Data/` belong to a separate cleaning workflow.
