# Customer Segmentation with K-Means

Segmenting 2,212 retail customers into six actionable groups, with a recommended marketing action for each, and a Streamlit app that predicts the segment of a new customer.

**Live demo:** [add your Streamlit link here after deploying]

## Business problem

A retailer treats all customers the same, so marketing budget is spread thin. Which customers drive revenue, which ones are worth a win-back campaign, and which channel suits each group?

## Key findings

| Segment | Customers | % of customers | % of spending | Avg. income | Avg. spending |
|---|---|---|---|---|---|
| Premium Spenders | 336 | 15.2% | 32.6% | 76,376 | 1,302 |
| Affluent Seniors | 321 | 14.5% | 28.9% | 73,919 | 1,208 |
| Active Online Shoppers | 429 | 19.4% | 27.9% | 59,483 | 873 |
| Older Budget Shoppers | 326 | 14.7% | 4.3% | 43,413 | 176 |
| Lapsing Budget Customers | 356 | 16.1% | 2.9% | 32,343 | 110 |
| Recent Budget Customers | 444 | 20.1% | 3.5% | 32,338 | 105 |

- Three segments (Premium Spenders, Affluent Seniors, Active Online Shoppers) are **49.1% of customers but 89.4% of spending**. Retaining them matters most.
- The three budget segments are about half of the customer base but only **10.7% of spending**, so they should be served through low-cost channels such as email.
- The two high-spending groups differ in age and channel: younger *Premium Spenders* and older, store-focused *Affluent Seniors* need different campaigns even though both spend a lot.

![Share of customers vs share of spending](assets/customers_vs_spending.png)

![Customer segments in PCA space](assets/pca_segments.png)

The recommended marketing action for each segment is stored in [`segments.py`](segments.py) and shown in the app.

## Approach

1. **Cleaning:** dropped 24 rows with missing income and 4 invalid records (three impossible birth years from 1893 to 1900, one income of 666,666). Left in, the income outlier distorts the scaling.
2. **Feature engineering:** `Age`, `Total_Spending` (sum of the six product categories).
3. **EDA:** distributions, correlations, spending and campaign acceptance by demographic group (see the notebook).
4. **Modelling:** seven features (`Age`, `Income`, `Total_Spending`, `NumWebPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`, `Recency`), standardised, then K-Means with k=6.
5. **Interpretation:** profiled each cluster, named the segments and wrote an action for each.
6. **Deployment:** Streamlit app that scores a new customer and shows the segment, its profile and the recommended action.

## Choosing the number of clusters

![Elbow and silhouette](assets/choosing_k.png)

The elbow curve has no sharp bend, and silhouette scores are highest at k=2 (0.328) and k=3 (0.266) and flat from k=4 onwards (k=6: 0.184). This means the segments **overlap**, which is typical for behavioural data. I chose k=6 because it gives specific groups that can be targeted differently (for example *Recent* vs *Lapsing* budget customers, which only differ in recency). If you only need a coarse split, k=3 is the statistically stronger option.

## Project structure

```
customer-segmentation/
├── app.py               # Streamlit app
├── train.py             # trains the model, saves models/ and assets/
├── segments.py          # shared cleaning, features, segment names and actions
├── notebooks/           # exploratory analysis and modelling
├── data/                # raw dataset
├── models/              # kmeans_model.pkl, scaler.pkl, segment_info.json
├── assets/              # charts used in this README
└── pyproject.toml
```

## Run locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

```bash
git clone https://github.com/<your-username>/customer-segmentation.git
cd customer-segmentation
uv sync
uv run python train.py        # trains the model and regenerates models/ and assets/
uv run streamlit run app.py   # opens the app in your browser
```

## Limitations and next steps

- Silhouette score of 0.184 shows overlapping segments. Segments are descriptive groupings, not sharp boundaries.
- Ages are calculated against 2025. The data was collected around 2012 to 2014, so the segments describe that customer base.
- Next: test segment stability across random seeds and samples, compare with hierarchical clustering or a Gaussian mixture, and add RFM-style features such as purchase frequency per category.

## Dataset and acknowledgements

- Dataset: Customer Personality Analysis (marketing campaign data) from Kaggle. Please check the licence on its Kaggle page.
- Built while following a tutorial: [add tutorial title and link]. I extended it with outlier removal, silhouette-based validation of k, rule-based segment naming, marketing recommendations and a deployed app.

## Author

[Your name] · BCA student, University of Lucknow · [LinkedIn link]
