# Unsupervised Learning

## KMeans Clustering · PCA · Anomaly Detection

![Day 10 - Unsupervised Learning](./Day-10.png)

Today, I moved from **supervised learning**, where models learn from labeled examples, to **unsupervised learning**, where models discover patterns in data without being given the correct answers.

I used a house-price dataset to explore three important unsupervised learning techniques:

- **KMeans** to group similar houses into natural market segments
- **Principal Component Analysis (PCA)** to reduce many features into a smaller number of informative components
- **Isolation Forest** to identify unusual houses without labeled anomaly data

## Project Files

| File | Description |
| --- | --- |
| `Unsupervised_Learning.ipynb` | Jupyter notebook containing the complete Day 10 analysis |
| `House_Price_prediction.csv` | House dataset used for clustering, PCA, and anomaly detection |
| `Day-10.png` | Day 10 project image |

## Tools and Libraries

- Python
- Jupyter Notebook
- NumPy and pandas
- Matplotlib and Seaborn
- scikit-learn

## What I Did

### 1. Prepared the Data

I loaded the house dataset and created useful features for the analysis:

- `House_Age` from `YearBuilt`
- `Total_Rooms` from bedrooms and bathrooms
- `Condition_enc` by mapping house conditions from Poor to Excellent onto values from 0 to 3
- One-hot encoded versions of the categorical `Location` and `Garage` features

I standardized the numerical data with `StandardScaler`. This is essential because KMeans uses distance and PCA uses variance; without scaling, features with larger numerical ranges could dominate the analysis.

### 2. Found Natural House Segments with KMeans

KMeans repeatedly assigns each data point to its nearest centroid and moves each centroid to the mean of its assigned points. The process continues until the centroids stabilize.

I compared values of `K` from 2 through 10 using:

- **Inertia:** the total squared distance between data points and their cluster centroids; lower values indicate tighter clusters.
- **Silhouette score:** measures how well each point fits its own cluster compared with neighboring clusters; higher values indicate clearer separation.

Using the elbow method together with the silhouette score, I selected **three clusters** and trained the final model. I then profiled each cluster using average area, bedrooms, house age, and price so the numerical groups could be interpreted as possible **budget**, **mid-range**, and **premium** housing segments.

I visualized:

- Area versus price, colored by cluster
- Average price for each cluster

> Cluster numbers are arbitrary labels. Their business meaning should always come from examining the feature values within each cluster.

### 3. Reduced Dimensions with PCA

PCA transforms correlated features into new, uncorrelated directions called **principal components**:

- PC1 captures the greatest amount of variance.
- PC2 captures the next greatest amount while remaining perpendicular to PC1.
- Additional components continue in decreasing order of explained variance.

I fitted PCA on the scaled, encoded features and calculated cumulative explained variance to determine how many components were needed to preserve at least **90% of the information**. I also projected the dataset onto two components so the house clusters could be viewed in a 2D plot.

Finally, I examined the PCA **loadings** to identify which original features contributed most strongly to PC1 and PC2. This helps translate mathematical components into understandable ideas such as house size or property quality.

### 4. Detected Unusual Houses with Isolation Forest

Isolation Forest identifies anomalies by repeatedly splitting the data. Unusual observations are easier to separate and therefore require fewer splits than typical observations.

I configured the model with `contamination=0.05`, representing an expected anomaly rate of approximately 5%. The model returns:

- `1` for a normal observation
- `-1` for an anomaly

I compared the descriptive statistics of anomalous houses and plotted normal and anomalous properties using area and price.

## What I Learned

- Unsupervised learning discovers hidden structure without target labels.
- KMeans requires the number of clusters to be selected before training.
- The elbow method and silhouette score are stronger when used together to choose `K`.
- Feature scaling is critical before distance- and variance-based methods such as KMeans and PCA.
- PCA can make high-dimensional data easier to visualize and can reduce redundant information before modeling.
- Explained variance shows how much information each principal component preserves.
- PCA loadings help explain what each component represents in terms of the original features.
- Isolation Forest can flag rare or unusual patterns without labeled examples.
- The contamination value is an assumption about the expected proportion of anomalies, not a guaranteed true fraud or error rate.
- Model output still requires domain knowledge: clusters need meaningful interpretation, and detected anomalies need investigation.

## Real-World Applications

| Technique | Example applications |
| --- | --- |
| KMeans | Customer segmentation, market analysis, document grouping, and image compression |
| PCA | Data visualization, feature reduction, noise reduction, and faster model training |
| Isolation Forest | Fraud detection, network intrusion detection, equipment monitoring, and defect detection |

## How to Run the Project

1. Clone or download this project.
2. Make sure Python and Jupyter Notebook are installed.
3. Install the required packages:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

4. Open `Unsupervised_Learning.ipynb`.
5. Run the notebook cells from top to bottom. Keep `House_Price_prediction.csv` in the same folder as the notebook.

## Knowledge Check

1. Why should the data be scaled before applying KMeans?
2. How do the elbow method and silhouette score help select the number of clusters?
3. What does an explained variance ratio of 0.40 mean for a principal component?
4. Why are PCA loadings useful?
5. What do `1`, `-1`, and `contamination=0.05` mean in Isolation Forest?



<details>
<summary><strong>Answer key</strong></summary>

**Answer:** KMeans assigns points using distance. A feature with large numerical values, such as area, could overpower a smaller-scale feature, such as bedrooms. Scaling gives the features a more comparable influence.

### 2. 

**Answer:** The elbow method looks for the point where adding more clusters produces only a small improvement in inertia. The silhouette score measures cluster cohesion and separation, with higher values generally being better. Considering both provides stronger evidence for choosing `K`.

### 3. 

**Answer:** It means that the component captures 40% of the total variance, or information represented by variation, in the scaled dataset.

### 4. 

**Answer:** Loadings show how strongly each original feature contributes to a principal component. They allow components to be interpreted in practical terms, such as a component representing house size because area, bedrooms, and bathrooms have strong loadings.

### 5. 

**Answer:** A prediction of `1` represents a normal observation, while `-1` represents a detected anomaly. A contamination value of `0.05` tells the model to treat approximately 5% of observations as outliers when setting its decision threshold.

## Key Takeaway

Day 10 showed me that useful machine learning does not always need labeled answers. KMeans can reveal groups, PCA can reveal the most important directions in complex data, and Isolation Forest can reveal unusual observations. Together, these techniques turn raw, unlabeled data into patterns that can support real business decisions.

---

**Day 10 of my AI Career Path - learning one concept, one model, and one project at a time.**
