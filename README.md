# Customer Segmentation with K-Means

A machine learning project that segments 2,212 retail customers into six actionable groups, provides targeted marketing recommendations for each segment, and includes a Streamlit application to predict the segment of a new customer.

**Live Demo:** [Customer Segmentation App](https://customer-segmentation-dxqxytvett3qfd49umexrj.streamlit.app/)

![App input form](assets/app_input.png)
![Prediction result](assets/app_result.png)

**GitHub Repository:** [View Source Code](https://github.com/quausain008/customer-segmentation)

## Business Problem

A retailer treats all customers the same, spreading its marketing budget across customers with different purchasing behaviours. Which customers drive revenue? Which ones need win-back campaigns? Which marketing channels are most suitable for each group?

This project uses K-Means clustering to identify customer segments and recommend targeted marketing strategies.

## Key Findings

| Segment | Customers | % of customers | % of spending | Avg. income | Avg. spending |
|---|---:|---:|---:|---:|---:|
| Premium Spenders | 336 | 15.2% | 32.6% | 76,376 | 1,302 |
| Affluent Seniors | 321 | 14.5% | 28.9% | 73,919 | 1,208 |
| Active Online Shoppers | 429 | 19.4% | 27.9% | 59,483 | 873 |
| Older Budget Shoppers | 326 | 14.7% | 4.3% | 43,413 | 176 |
| Lapsing Budget Customers | 356 | 16.1% | 2.9% | 32,343 | 110 |
| Recent Budget Customers | 444 | 20.1% | 3.5% | 32,338 | 105 |

### Business Insights

- Three segments (Premium Spenders, Affluent Seniors and Active Online Shoppers) represent **49.1% of customers but 89.4% of total spending**. Retaining these customers is a major business priority.
- The three budget segments account for approximately half of the customer base but only **10.7% of spending**. Low-cost marketing channels, such as email, may be more suitable.
- Premium Spenders and Affluent Seniors have different age and shopping-channel characteristics, so they require different marketing strategies despite both being high-spending groups.

![Share of customers vs share of spending](assets/customers_vs_spending.png)

![Customer segments in PCA space](assets/pca_segments.png)

PCA compresses seven features into two axes, so some overlap is expected. This matches the silhouette score of 0.18.

Marketing recommendations for each segment are defined in [`segments.py`](segments.py) and displayed in the Streamlit application.

## Approach

1. **Data Cleaning:** Removed 24 rows with missing income and 4 invalid records (three impossible birth years between 1893 and 1900, and one income value of 666,666).
2. **Feature Engineering:** Created `Age` and `Total_Spending` (sum of the six product categories).
3. **Exploratory Data Analysis:** Analysed distributions, correlations, spending patterns and campaign acceptance across demographic groups.
4. **Modelling:** Selected seven features: `Age`, `Income`, `Total_Spending`, `NumWebPurchases`, `NumStorePurchases`, `NumWebVisitsMonth` and `Recency`. Standardised the features and applied K-Means clustering with k=6.
5. **Segment Interpretation:** Analysed cluster profiles, assigned meaningful segment names and developed marketing recommendations.
6. **Deployment:** Developed a Streamlit application that predicts a new customer's segment and displays the segment profile and recommended marketing action.

## Choosing the Number of Clusters

![Elbow and silhouette analysis](assets/choosing_k.png)

The elbow curve does not show a sharp bend. Silhouette scores are highest at k=2 (0.328) and k=3 (0.266), then remain relatively low from k=4 onwards (k=6: 0.184).

This indicates overlapping customer segments, which is common in behavioural data.

I selected **k=6** because it provides more specific customer groups that can be targeted with different marketing strategies. For example, Recent Budget Customers and Lapsing Budget Customers can be distinguished by recency.

For a simpler, broader segmentation, k=3 is the statistically stronger option based on silhouette score.

## Project Structure

```text
customer-segmentation/
├── app.py
├── train.py
├── segments.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── notebooks/
│   └── customer_segmentation.ipynb
├── data/
│   └── customer_segmentation.csv
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── segment_info.json
└── assets/
    ├── choosing_k.png
    ├── customers_vs_spending.png
    └── pca_segments.png
```

## Run Locally

**Requirements:** Python 3.13+ and pip.

Clone the repository:

```bash
git clone https://github.com/quausain008/customer-segmentation.git
cd customer-segmentation
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model (optional, as trained model files are already included):

```bash
python train.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Limitations and Next Steps

- The silhouette score of 0.184 indicates overlapping segments. These are descriptive customer groupings rather than sharply separated clusters.
- Age is calculated against 2025, while the dataset was collected around 2012–2014. Therefore, the segments describe the customer base represented by that historical dataset.
- Future improvements could include testing segment stability across random seeds and samples, comparing hierarchical clustering and Gaussian mixture models, and adding RFM-style features.

## Dataset and Acknowledgements

- Dataset: [Customer Segmentation – Clustering (Kaggle)](https://www.kaggle.com/datasets/vishakhdapat/customer-segmentation-clustering), by vishakhdapat, licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). A copy is included in `data/` for reproducibility.
- **Learning Resource:** [Customer Segmentation Using Machine Learning (K-Means Clustering)](https://www.youtube.com/watch?v=-LGwdrajMZ0).

The tutorial helped me understand the concepts and workflow of customer segmentation using K-Means clustering. I then applied these learnings to my own project, including data cleaning, feature engineering, model evaluation, customer segment interpretation, business insights, marketing recommendations and Streamlit application development.

## Author

**Quausain Khan**

[LinkedIn](https://www.linkedin.com/in/quausain-khan)
