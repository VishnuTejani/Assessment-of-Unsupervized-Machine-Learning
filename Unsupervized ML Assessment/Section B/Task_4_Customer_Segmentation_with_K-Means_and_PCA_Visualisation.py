# Section B - Task 4
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from pathlib import Path
np.random.seed(42)
df=pd.DataFrame({'monthly_orders':np.concatenate([np.random.randint(1,6,50),np.random.randint(10,16,50),np.random.randint(20,31,50)]),
 'avg_order_value':np.concatenate([np.random.uniform(100,250,50),np.random.uniform(300,500,50),np.random.uniform(600,1000,50)]).round(2),
 'avg_delivery_rating':np.concatenate([np.random.uniform(1,2,50),np.random.uniform(2.5,3.5,50),np.random.uniform(4,5,50)]).round(2)})
X_scaled=StandardScaler().fit_transform(df)
inertia=[]
for k in range(2,10):
    model=KMeans(n_clusters=k,random_state=42,n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)
print(pd.DataFrame({'k':range(2,10),'inertia':inertia}).round(2).to_string(index=False))
folder=Path(__file__).resolve().parent
plt.figure()
plt.plot(range(2,10),inertia,marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.xticks(range(2,10))
plt.grid()
plt.tight_layout()
plt.savefig(folder/'Elbow_Method.png',dpi=150)
plt.show()
# The elbow is at k=3 for this synthetic dataset.
kmeans=KMeans(n_clusters=3,random_state=42,n_init=10)
df['Cluster']=kmeans.fit_predict(X_scaled)
print('\nCluster counts:\n',df['Cluster'].value_counts().sort_index())
X_pca=PCA(n_components=2).fit_transform(X_scaled)
plt.figure()
for i in range(3):
    mask=df['Cluster']==i
    plt.scatter(X_pca[mask,0],X_pca[mask,1],label=f'Cluster {i}')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Customer Segmentation using PCA')
plt.legend()
plt.tight_layout()
plt.savefig(folder/'PCA_Clusters.png',dpi=150)
plt.show()
