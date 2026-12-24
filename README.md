# Diabetes Risk Explorer

A diabetes risk demo built from the Pima Indians dataset: enter a few health measurements, see how closely the profile resembles patients who had diabetes, and see how far the model can be trusted.

**Built with:** Python, pandas, scikit-learn, Streamlit. **Result:** a Random Forest with AUC 0.82 and recall 0.61 on 154 test patients, with its limits stated openly.

**Try the app: https://diabetes-risk-explorer-ly.streamlit.app/**

If the app shows a "gone to sleep" screen, click the button to wake it. This takes about 30 seconds.

> This is a student learning project. It is not medical advice and not a diagnosis.

![The app's input form](images/form.png)
![A flagged result](images/result.png)
![The "what if the flag line moved?" slider](images/slider.png)

## How it works

1. **Clean:** in this dataset a 0 sometimes means "not measured" (for example, a blood pressure of 0). I turned those zeros into blanks.
2. **Split:** 614 patients for training and 154 for testing. The test patients stay hidden until the end.
3. **Pipeline:** one scikit-learn Pipeline fills the blanks with the median of the training patients, rescales the numbers, and trains the model. Because it learns only from the training patients, the test results are not inflated by data leakage.
4. **Compare:** I compared four models on a held-out test set, then repeated the comparison 50 times with cross-validation. Logistic Regression and the Random Forest came out about equal, and I kept the Random Forest.
5. **App:** the Streamlit app loads the saved Pipeline, shows a score, warns when a value is outside the range the model learned from, and lets you move the flag line to see the trade-off.

## Results

Repeating the test 50 times on all 768 patients (5-fold cross-validation, 10 repeats; mean give or take spread):

| Model | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.77 ± 0.03 | 0.71 ± 0.06 | 0.56 ± 0.07 | 0.84 ± 0.03 |
| Decision Tree | 0.70 ± 0.04 | 0.57 ± 0.06 | 0.58 ± 0.07 | 0.67 ± 0.04 |
| Decision Tree (depth 4) | 0.73 ± 0.03 | 0.62 ± 0.06 | 0.65 ± 0.10 | 0.79 ± 0.04 |
| **Random Forest (chosen)** | 0.76 ± 0.03 | 0.68 ± 0.05 | 0.60 ± 0.05 | 0.83 ± 0.03 |

**Why the Random Forest:** Logistic Regression and the Random Forest are practically tied, and a simpler Logistic Regression would also be a reasonable choice. I kept the Random Forest because it catches slightly more patients with diabetes (recall 0.60 against 0.56) and was already trained and deployed. The depth-4 tree's good single-split result (accuracy 0.79) did not hold up (0.73 on average). Tuning the Random Forest made the test result slightly worse, so I kept the untuned version.

At the app's default flag line (score above 0.50), the model caught 33 of the 54 patients with diabetes, missed 21, and wrongly flagged 14 of the 100 patients without diabetes.

## Limitations

**Does missing data matter?** I retrained without Insulin and SkinThickness (about half and 3 in 10 of their values were hidden zeros). Nothing changed: AUC stayed at 0.84 (Logistic Regression) and 0.83 (Random Forest), and recall moved by at most 0.01. In this data those two columns add no measurable value. The app still accepts them, and "I don't know" is fine.

## Limitations

- The model learned from 768 women aged 21 or older of Pima heritage. It may not work for men, younger people or other populations.
- It misses about 4 in 10 people who do have diabetes.
- Half of the insulin values and about 3 in 10 skin-fold values in the data were missing, and the data set is small.
- The score shows how much a profile resembles diabetic patients in the data. It is not a personal chance of having diabetes.
- The glucose value must be the 2-hour value from a glucose tolerance test. A fasting or random glucose is not comparable and would give a misleadingly low score.

## Decisions and why

1. **Zeros became blanks.** A blood pressure of 0 is impossible, so a 0 means "not measured". Keeping zeros as numbers would have distorted the charts and the model.
2. **Blanks are filled inside the pipeline, after the split.** Filling first lets the test patients influence the typical values (data leakage). The pipeline learns them from the training patients only.
3. **I kept the Random Forest although Logistic Regression is as good.** The Random Forest catches slightly more patients with diabetes (recall 0.60 against 0.56) and was already trained and deployed.
4. **Models are judged by repeated cross-validation, not one split.** On the single 154-patient test, the depth-4 tree looked best (accuracy 0.79), but over 50 runs it averaged 0.73.
5. **The flag line stays at 0.50, and the slider is for exploring only.** The same 154 patients measured the model, so a line tuned on them would look better than it really is.

## Run it yourself

Use Python 3.12 or 3.13 (the pinned scikit-learn 1.6.1 does not install on 3.14).

```
pip install -r requirements.txt
streamlit run app.py
```

To rerun the analysis, open `diabetes_notebook.ipynb` in Google Colab and upload `diabetes.csv` when asked.

## Files

- `diabetes_notebook.ipynb`: the full analysis, with charts and results
- `app.py`: the Streamlit app
- `models/`: the trained model (one scikit-learn Pipeline)
- `results/`: the model's scores on the test patients, used by the slider
- `images/`: screenshots for this README
- `requirements.txt`: package versions

## Data

The data is not included in this repository. I downloaded `diabetes.csv` from [Pima Indians Diabetes Database on Kaggle](https://www.kaggle.com/datasets/mragpavank/diabetes), whose license is listed as "Unknown", so I link to it instead of copying it.

The data comes from the National Institute of Diabetes and Digestive and Kidney Diseases (donor: Vincent Sigillito, via the UCI Machine Learning Repository). Citation: Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., and Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care, 261-265. IEEE Computer Society Press.

## License

The code in this repository is under the MIT license. The dataset keeps its original owners' terms.
