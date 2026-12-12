# Customer Segmentation and Repeat-Purchase Prediction

Segment retail customers with RFM analysis, check whether the segments really predict future behaviour, and build a model that predicts who will buy again in the next 90 days.

Data: UCI Online Retail II, about 1M transactions from a UK online gift retailer (Dec 2009 to Dec 2011).

**Live app:** [add your Streamlit link here]

## Key results

| Question | Result |
|---|---|
| Is revenue concentrated? | Champions and Loyal customers are 34% of customers and generate 79% of revenue |
| Do the segments predict behaviour? | Share who bought again within 90 days: Champions 81%, Hibernating 15% |
| How good is the model? | LightGBM ROC-AUC 0.79 on a held-out test set, versus 0.76 for a recency-only rule |
| Does it help with targeting? | The top 20% of customers by predicted probability bought again at 82%, versus 43% overall (1.9x) and 73% when ranked by recency alone |

## What is in this repo

| File | Purpose |
|---|---|
| `customer_segmentation_repeat_purchase.ipynb` | Full analysis: cleaning, RFM, validation, model, scoring |
| `customer_repeat_scores.csv` | Every customer scored as of the day after the last transaction |
| `app.py` | Streamlit app to filter customers by segment, probability and spend |
| `requirements.txt` | App dependencies |

## Approach

1. **Cleaning.** Started with 1,067,371 rows and kept 805,549 after removing rows with no customer ID, cancelled invoices (invoice numbers starting with "C") and non-positive quantity or price. Added `TotalPrice = Quantity x Price`.
2. **RFM segmentation.** Scored 5,878 customers on recency, frequency and monetary value in quintiles (reference date 2011-12-11) and mapped recency and frequency scores to 10 named segments.
3. **Do the segments mean anything?** Rebuilt the segments using only data before a cutoff (2011-09-10) and checked who actually bought in the following 90 days.
4. **Repeat-purchase model.** Features were built from data before the cutoff only, so nothing from the future leaks in. The label is whether the customer bought again after the cutoff. Features: recency, frequency, monetary, average order value, number of distinct products, total items, and orders in the 90 days before the cutoff. Used a stratified 80/20 train/test split, 5-fold cross-validation on the training part, and compared logistic regression and LightGBM against a one-line recency rule.
5. **Scoring.** Retrained LightGBM on all 5,281 labelled customers, rebuilt the features as of the day after the last transaction and saved a probability for every customer.

## Results in detail

### Segments

Customer counts and revenue shares use the segmentation as of the end of the data. The repeat rate uses segments rebuilt at the cutoff, so the segment sizes differ slightly.

| Segment | Customers | % of customers | % of revenue | Bought again within 90 days |
|---|---|---|---|---|
| Champions | 852 | 14.5% | 51.8% | 81% |
| Loyal customers | 1,147 | 19.5% | 27.1% | 65% |
| Potential loyalists | 713 | 12.1% | 4.6% | 51% |
| Need attention | 269 | 4.6% | 1.9% | 38% |
| Can't lose | 71 | 1.2% | 3.3% | 37% |
| Promising | 110 | 1.9% | 0.2% | 34% |
| At risk | 750 | 12.8% | 5.8% | 31% |
| About to sleep | 388 | 6.6% | 1.2% | 24% |
| Hibernating | 1,522 | 25.9% | 3.8% | 15% |
| New customers | 56 | 1.0% | 0.1% | 58% |

### Models

The overall repeat rate is 43.4%, so accuracy would be a poor metric. ROC-AUC measures how well each method ranks returning customers above non-returning ones.

| Method | 5-fold CV AUC (training data) | Test AUC |
|---|---|---|
| Recency-only rule (most recent buyers first) | 0.764 | 0.763 |
| Logistic regression | 0.789 (+/- 0.012) | not scored on test |
| LightGBM (final model) | 0.795 (+/- 0.013) | 0.791 |

Contacting the top 20% of test customers (211 of 1,057):

| Ranking | Repeat rate in the group | Share of all returners reached |
|---|---|---|
| Recency-only rule | 73.5% | 33.8% |
| LightGBM | 82.5% | 37.9% |

## What did not work, and decisions made

- **A recency-only rule is a strong baseline.** It already reaches AUC 0.76. The model improves on it, but the gain is modest.
- **Extra features added little.** Adding order value, product variety, items bought, orders in the last 90 days and tenure moved cross-validated AUC by only 0.003 to 0.005, which is within the fold-to-fold noise of about 0.012.
- **Tenure was dropped.** Customer tenure grows automatically as the cutoff moves later. Today's customers reached 738 days of tenure, but the model had only seen up to 647 during training, and tree models cannot extrapolate. Removing it cost at most 0.004 AUC.

## Limitations

- One cutoff date and about two years of data. The 90-day window (Sept to Dec 2011) covers the retailer's busy pre-Christmas period, so repeat rates may be lower in other seasons.
- Many customers are wholesalers, so very large orders are normal and averages are pulled up by a few big buyers.
- The test set has 1,057 customers, so small differences between models are within noise.
- Probabilities are used for ranking and have not been calibrated.
- Scores for the current date cannot be checked against outcomes, because the data ends there.
- The model predicts who is likely to return, not who would respond to an offer. Measuring that needs an A/B test.

## Run it yourself

The app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The notebook: download the dataset from [Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci), save it as `online_retail_II.csv`, and run the notebook from top to bottom.

## Tech stack

Python, pandas, scikit-learn, LightGBM, Streamlit.

## Credits

- Dataset: [UCI Online Retail II](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
- Started from the public Kaggle notebook [Customer Segmentation with RFM](https://www.kaggle.com/code/buseyldrm/customer-segmentation-with-rfm) by buseyldrm, and extended it with time-based validation, a repeat-purchase model and this app.
