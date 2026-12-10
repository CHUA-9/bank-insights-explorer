# Bank Insights Explorer

Analytical application for AIT403 Advanced Data Analysis, Task C. It is a Streamlit web app that
brings together the results of the two analysis notebooks, one for Task A and one for Task B.

## How to run it

1. Install Python 3.10 or newer.
2. Open a terminal in this folder (the folder that contains `app.py`).
3. Install the libraries once:

   ```
   pip install -r requirements.txt
   ```

4. Start the app:

   ```
   streamlit run app.py
   ```

5. The app opens in the browser at http://localhost:8501. If it does not open by itself, paste that address
   into the browser.

No internet connection is needed once the libraries are installed. All data is inside the `data` folder.

## Pages

| Page | What it does |
|---|---|
| Home | Short summary of both data sets and the main numbers |
| Campaign explorer | Filter clients by job, age, contact type, previous outcome and month, then see the subscription rate for any breakdown and compare subscribers with non subscribers |
| PCA | Scree plot, cumulative variance, loadings and an interactive scatter of any two principal components |
| Client segments | Profiles of the five K Means segments, comparison with the average client and CSV download of each segment |
| Complaint topics | The 13 NMF topics with their top terms, trend in 2023, official CFPB issue, outcome and searchable example complaints |
| Topic finder | Type or paste a new complaint and the app scores it against the same 13 topics and lists similar complaints |
| Findings | Findings, evidence and recommendations for Task D |

## Files

| File | Content |
|---|---|
| `app.py` | The Streamlit app with all pages and charts |
| `topic_model.py` | Cleans new complaint text with the Task B notebook rules and scores it with the saved TF-IDF weights and NMF topics |
| `requirements.txt` | Python libraries needed to run the app |
| `.streamlit/config.toml` | Light theme and app settings |
| `data/bank_clusters.parquet` | 41,176 bank clients with their PCA scores, cluster number and cluster label |
| `data/cluster_profiles.csv` | Average profile of each of the five clusters |
| `data/kmeans_k_selection.csv` | Inertia and silhouette score for k from 1 to 10 |
| `data/pca_variance.csv` | Eigenvalues and explained variance of the eight components |
| `data/pca_loadings.csv` | Loadings of the eight variables on the five kept components |
| `data/complaint_topics.parquet` | 15,106 complaints with their dominant topic, topic shares and the start of the story |
| `data/topic_summary.csv` | Size, coherence, top terms and money back rate of each topic |
| `data/topic_terms.csv` | Top 15 terms and weights of each topic |
| `data/nmf_k_selection.csv` | Coherence, diversity and reconstruction error for 4 to 20 topics |
| `data/text_model.npz` | TF-IDF vocabulary, IDF weights and the NMF topic matrix |
| `data/text_settings.json` | Stop words, word forms and topic labels used when cleaning new text |

The files in `data` are compact copies of the outputs written by the two analysis notebooks. The scoring in `topic_model.py` was checked against the
scikit-learn models on 800 complaints and gave the same cleaned text and the same dominant topic for all of them.
