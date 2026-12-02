import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path

folder = Path(__file__).resolve().parent
np.random.seed(42)
df = pd.DataFrame({
    'monthly_orders': np.concatenate([np.random.randint(1, 6, 50), np.random.randint(10, 16, 50), np.random.randint(20, 31, 50)]),
    'avg_spend': np.concatenate([np.random.uniform(100, 250, 50), np.random.uniform(300, 500, 50), np.random.uniform(600, 1000, 50)]).round(2),
    'avg_rating': np.concatenate([np.random.uniform(1, 2, 50), np.random.uniform(2.5, 3.5, 50), np.random.uniform(4, 5, 50)]).round(2)
})
df.to_csv(folder / 'customers.csv', index=False)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
inertia = []
for k in range(2, 10):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)
print('Elbow Method:')
for k, value in zip(range(2, 10), inertia):
    print(k, round(value, 2))
plt.figure()
plt.plot(range(2, 10), inertia, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.xticks(range(2, 10))
plt.savefig(folder / 'Elbow_Method.png', bbox_inches='tight')
plt.show()

# Three groups are visible in the elbow curve.
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X_scaled)
print('\nCluster Counts:')
print(df["Cluster"].value_counts().sort_index())
print('\nCentroids (standardized units):')
print(scaler.inverse_transform(model.cluster_centers_).round(2))
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure()
for i in range(3):
    plt.scatter(X_pca[df['Cluster'] == i, 0], X_pca[df['Cluster'] == i, 1], label=f'Cluster {i}')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Customer Segmentation using PCA')
plt.legend()
plt.savefig(folder / 'PCA_Clusters.png', bbox_inches='tight')
plt.show()