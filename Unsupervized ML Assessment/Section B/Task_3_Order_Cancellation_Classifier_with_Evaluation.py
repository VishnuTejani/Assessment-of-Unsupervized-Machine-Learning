# Section B - Task 3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
np.random.seed(42)
n=200
df=pd.DataFrame({'order_value':np.random.uniform(100,1500,n).round(2),
 'delivery_distance_km':np.random.uniform(1,15,n).round(2),
 'hour_of_day':np.random.randint(0,24,n),
 'restaurant_rating':np.random.uniform(1,5,n).round(2)})
risk=df['delivery_distance_km']/15+(5-df['restaurant_rating'])/4+df['order_value']/1500+np.random.uniform(0,0.8,n)
df['cancelled']=(risk>=risk.quantile(0.77)).astype(int)
print('Target distribution (%):\n',df['cancelled'].value_counts(normalize=True)*100)
X=df.drop(columns='cancelled')
y=df['cancelled']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model=RandomForestClassifier(random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print('\nClassification report:\n',classification_report(y_test,y_pred,zero_division=0))
tn,fp,fn,tp=confusion_matrix(y_test,y_pred,labels=[0,1]).ravel()
print('Confusion matrix:')
print('          Predicted 0   Predicted 1')
print(f'Actual 0  TN = {tn:<8} FP = {fp}')
print(f'Actual 1  FN = {fn:<8} TP = {tp}')