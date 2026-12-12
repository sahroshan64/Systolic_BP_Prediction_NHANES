# **Predicting Systolic Blood Pressure Using NHANES 2021–2023**

**Module:** LDS7003M – Artificial Intelligence and Machine Learning
**Assessment:** Component 2 – Group Project

## **Project Overview**

This project explores whether an adult's systolic blood pressure (SBP) can be estimated using demographic information, body measurements, blood test results and lifestyle factors, without directly measuring their blood pressure.

We use data from the **NHANES August 2021–August 2023 survey**, published by the US CDC. After filtering, the dataset contains 6,117 adults aged 18 or above with at least two systolic blood pressure readings.

The target variable is the average of the available oscillometric readings (`BPXOSY1–3`).

### **Models and Approach**

We compare six approaches:

* Mean baseline
* Linear Regression
* Ridge Regression
* Support Vector Regression (RBF)
* Random Forest
* Histogram-based Gradient Boosting

The workflow includes data cleaning, exploratory analysis, an 80/20 train-test split, 5-fold cross-validation, feature selection and hyperparameter tuning.

Models are evaluated using RMSE, MAE and R². The final evaluation also looks at prediction errors across different blood pressure ranges and demographic groups.

## **1\. Getting Started**

Tested with Python 3.12.3 on Windows.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## **2\. Downloading the Data**

Raw NHANES files are not included in the repository. Download all 12 files into `data/raw/` by running:

```
python src/download_data.py
```

The files cover:

| Files                             | Information                         |
| --------------------------------- | ----------------------------------- |
| `DEMO_L`                        | Demographics and survey weights     |
| `BPXO_L`                        | Oscillometric blood pressure        |
| `BMX_L`                         | Body measurements                   |
| `GHB_L`, `TCHOL_L`, `HDL_L` | Blood test results                  |
| `SMQ_L`, `ALQ_L`              | Smoking and alcohol                 |
| `PAQ_L`, `SLQ_L`              | Physical activity and sleep         |
| `DIQ_L`, `BPQ_L`              | Diabetes and blood pressure history |

Codebooks are available from the [NHANES website](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/).

Data use follows the [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html).

## **3\. Running the Notebooks**

Run the notebooks in the following order, starting from the project root:

```
jupyter notebook
```

| No. | Notebook                              | Purpose                                                     |
| --- | ------------------------------------- | ----------------------------------------------------------- |
| 01  | `01_download_merge.ipynb`           | Initial data download, merge and feasibility check          |
| 02  | `02_merge_clean.ipynb`              | Merge all files, handle missing values and prepare features |
| 03  | `03_eda.ipynb`                      | Explore blood pressure, distributions and relationships     |
| 04  | `04_models_cv.ipynb`                | Train and compare the six models using cross-validation     |
| 05  | `05_feature_selection_tuning.ipynb` | Feature selection and hyperparameter tuning                 |
| 06  | `06_final_evaluation.ipynb`         | Final test results and subgroup error analysis              |

Run them individually in Jupyter, or execute them from the command line:

```
cd notebooks

for nb in 01_download_merge 02_merge_clean 03_eda 04_models_cv 05_feature_selection_tuning 06_final_evaluation; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

Results are saved in the `results/` and `figures/` directories.

## **4\. Demo Application**

We also developed a small Streamlit application to demonstrate the final model.

It allows users to:

* Enter personal measurements and lifestyle information to get an estimated SBP.
* Leave unknown fields empty and let the model handle missing values.
* Load a sample from the held-out test set and compare predicted and actual readings.
* View a prediction interval and explore some of the model's prediction errors.

Start the application with:

```
streamlit run app.py
```

Open [http\://localhost:8501](http://localhost:8501) in your browser.

The application is intended for educational demonstration only and should not be used for medical decisions.

## **5\. Project Configuration**

Shared settings, preprocessing pipelines and model definitions are maintained in `src/bp_tools.py`.

Some important project decisions are:

| Setting                | Value     | Description                                                           |
| ---------------------- | --------- | --------------------------------------------------------------------- |
| `MIN_READINGS`       | `2`     | Minimum systolic readings required                                    |
| `INCLUDE_BP_HISTORY` | `False` | Excludes previous high BP diagnosis and BP medication information     |
| `INCLUDE_RACE`       | `True`  | Includes race/ethnicity for model development and subgroup evaluation |

## **6\. Reproducibility**

* Random seed (`42`) is used throughout the project.
* The train-test split is saved and reused across notebooks.
* Preprocessing and feature selection are included in the pipeline to avoid data leakage during cross-validation.
* Package versions are pinned in `requirements.txt`.

## **7\. Repository Structure**

```
├── README.md
├── requirements.txt
├── app.py
├── .streamlit/
├── src/
│   ├── bp_tools.py
│   └── download_data.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── results/
└── figures/
```

Raw and processed datasets are generated locally and are not committed to the repository.

## **8\. Use of AI**

We used AI tools to draft and revise some written explanations (notebook takeaways, the conclusions, parts of this README and some slide text), to debug errors, and to suggest layout and wording for the demo app. AI also fixed bugs and assisted with parts of the code, to save time and work more effectively. The group decided the sample, the target, which features to exclude, and which model to keep. Every figure and metric in the notebooks and slides was checked against our own run. We are responsible for the analysis and the conclusions.
