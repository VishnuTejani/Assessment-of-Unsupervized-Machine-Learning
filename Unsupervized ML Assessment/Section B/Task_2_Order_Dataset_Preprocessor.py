# Section B - Task 2
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.DataFrame({'order_id':range(1,13),
 'restaurant_rating':[4.2,3.5,np.nan,4.8,3.9,4.1,np.nan,4.5,3.2,4.7,3.8,4.0],
 'payment_method':['Cash','Card','Wallet']*4,
 'cuisine_type':['Indian','Chinese','Italian','Fast Food']*3,
 'order_value':[250.,450.,300.,600.,200.,350.,500.,700.,150.,800.,400.,550.]})
print('Original dataset:\n',df.to_string(index=False))
df['restaurant_rating']=df['restaurant_rating'].fillna(df['restaurant_rating'].mean())
print('\nMissing values:\n',df.isnull().sum())
df=pd.get_dummies(df,columns=['payment_method','cuisine_type'],dtype=int)
cols=['restaurant_rating','order_value']
scaler=MinMaxScaler()
df[cols]=scaler.fit_transform(df[cols])
print('\nPreprocessed dataset:\n',df.round(3).to_string(index=False))