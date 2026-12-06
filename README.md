# 💊 NHS Antidepressant Prescribing — Trends, Drivers & Forecasts

> Longitudinal analysis of **real NHS England prescribing data** (Jan 2021 – Oct 2024): what is driving
> antidepressant volume and cost, how the seven NHS regions differ, and what the next 12 months are likely to
> bring — using time-series forecasting, machine learning, SHAP explainability and anomaly detection.

### 🔴 [Open the live interactive app →](ADD-YOUR-STREAMLIT-LINK-HERE)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-SARIMAX-4B8BBE?style=flat)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-9B59B6?style=flat)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

---

## 📌 Overview

The dataset is the NHS Business Services Authority (NHSBSA) **Prescription Cost Analysis** for
antidepressants (BNF section 4.3), aggregated by month, NHS region and drug:

- **9,455 rows** · **46 months** (Jan 2021 – Oct 2024) · **7 NHS regions** · **32 drugs**
- **333 million prescription items** costing **£932 million**

> ⚠️ **Partial final year:** 2024 data ends in October. Full-year totals would make 2024 look like a fall,
> so all year-on-year comparisons here use **January–October** of each year.

---

## 🔍 Key Findings

| | Finding |
|---|---|
| 📈 **More prescriptions, lower spend** | Items rose **+12.3%** while cost fell **−23.5%** (Jan–Oct 2024 vs 2021) |
| 💷 **Cost per item fell by a third** | Average cost per item dropped from **£3.63 to £2.47** |
| 🥇 **Sertraline leads everywhere** | Most-prescribed antidepressant nationally (**85.4m items**) and in **all 7 regions** |
| 📉 **Sertraline drove the savings** | Its cost per item fell from **£4.86 (2021) to £1.54 (2022)**, saving **£39.7m** — the single biggest driver of the cost decline |
| 📈 **Venlafaxine is the biggest cost riser** | **+£8.4m**, with the highest cost per item among high-volume drugs (£7.01 vs £2.41 for sertraline) |
| 🗺️ **Uneven regional growth** | Items grew most in **North East & Yorkshire (+17.4%)** and **London (+16.9%)**, least in the **South West (+4.9%)**; cost fell in every region (−21% to −27%) |
| 📅 **Working days drive monthly swings** | Monthly volume follows the number of GP working days (e.g. the short-February dip) — adding working days to the same SARIMA model cuts forecast error from **4.0% to 1.4%** |
| 🚨 **Price events are national** | Anomaly detection finds cost-per-item spikes that hit all regions in the same month (e.g. escitalopram, May 2024) — pointing to national supply/price events rather than local prescribing |

---

## 🔮 Forecasting & Machine Learning

**National monthly items — last 10 months held out:**

| Model | MAPE |
|---|---|
| Seasonal naive ("same month last year") | 5.5% |
| Holt-Winters (additive trend + seasonality) | 4.3% |
| SARIMA(1,1,1)(0,1,1)₁₂ | 4.0% |
| **SARIMAX + working days** | **1.4%** |

**XGBoost next-month model** across all 210 region × drug series (lags, rolling mean, calendar, working
days), trained on 2022–2023 and tested on Jan–Oct 2024: **2.2% national error** vs 4.5% for a naive
"same as last month" forecast. Explained with **SHAP**.

---

## 🖥️ Interactive App

| Tab | What you can do |
|---|---|
| 📌 **Overview** | Headline KPIs and findings, volume vs cost index |
| 📈 **National Trends** | Monthly items and cost, cost per item, like-for-like years, working-day effect, month × year heatmap |
| 🗺️ **Regional** | Regional trends, growth vs cost change, cost per item, drug mix by region |
| 💊 **Drug Explorer** | Top drugs by volume vs cost, **waterfall charts of what drove the change**, per-drug deep dive |
| 🔮 **Forecasting** | 12-month forecast with 95% intervals for any region / drug, plus model back-test |
| 🤖 **ML & SHAP** | XGBoost across all region × drug series with SHAP explanations |
| 💷 **Budget Planner** | Forecast next 12 months' spend and test volume growth and price-change scenarios |
| 🚨 **Anomalies** | Flag unusual months for any region / drug; national price-spike table |
| ℹ️ **Data & Methods** | Sources, methods, limitations, CSV download |

---

## ⚙️ Methodology

```
NHSBSA Prescription Cost Analysis (antidepressants, BNF 4.3) — region × drug × month
        ↓
Cleaning & aggregation (Pandas) · like-for-like Jan–Oct comparisons
        ↓
Descriptive analysis — national, regional and drug-level trends; cost per item; change decomposition
        ↓
Calendar features — GP working days (weekdays minus England bank holidays)
        ↓
Forecasting — seasonal naive · Holt-Winters · SARIMA · SARIMAX + working days (10-month back-test)
        ↓
Machine learning — XGBoost on 210 region × drug series + SHAP
        ↓
Anomaly detection — deviation from a 5-month rolling median, robust z-scores
        ↓
Budget scenarios — per-drug volume forecast × recent cost per item × user assumptions
```

---

## 🗂️ Repository Structure

```
antidepressants_prescription/
├── app.py                                # Streamlit app
├── requirements.txt
├── .streamlit/config.toml                # app theme
├── data/
│   ├── BSA_ODP_PCA_REGIONAL_DRUG_SUMMARY.csv   # region × drug × month (9,455 rows)
│   └── BSA_ODP_PCA_REGIONAL_SUMMARY.csv        # region × month totals
├── Digdata_NHS_python_path.ipynb         # original exploratory notebook (Google Colab)
└── README.md
```

The notebook is the original exploratory analysis from the Data Inspiration Group *Digdata* programme
(Pandas aggregation, Matplotlib/Seaborn charts). The findings above are the verified results, calculated in
the app with like-for-like comparisons.

---

## 🚀 Run Locally

```bash
git clone https://github.com/anujag14/antidepressants_prescription.git
cd antidepressants_prescription
pip install -r requirements.txt
streamlit run app.py
```

---

## ⚠️ Limitations

- **Items are not patients** — one patient can receive several items, and pack sizes vary.
- **Regional totals are not population-adjusted** — per-capita rates would need ONS or GP list-size data.
- **Cost reflects national pricing** (Drug Tariff, price concessions), not only local prescribing choices.
- The budget planner is a **financial planning illustration**, not clinical guidance: prescribing decisions
  are made by clinicians with patients, following NICE guidance.

---

## 📊 Data Source

[NHSBSA Open Data Portal — Prescription Cost Analysis (PCA) monthly data](https://opendata.nhsbsa.net/dataset/prescription-cost-analysis-pca-monthly-data),
as prepared for the NHS England *Digdata* programme.
Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

---

## 👩‍💻 Author

**Anuja Gaikwad** — MSc Data Science (Distinction), Coventry University
📧 anujag1430@gmail.com &nbsp;|&nbsp; 🔗 [LinkedIn](https://www.linkedin.com/in/anujagaikwad) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/anujag14)

## 📄 License

MIT License — free to use and adapt with attribution.


