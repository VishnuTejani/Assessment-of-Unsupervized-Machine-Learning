# Section C - Food Delivery Customer Intelligence System
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 200
orders = pd.DataFrame({
    'order_value': np.random.uniform(100, 1500, n).round(2),
    'delivery_distance_km': np.random.uniform(1, 15, n).round(2),
    'restaurant_rating': np.random.uniform(1, 5, n).round(2)
})
risk = (orders['order_value']/1500 + orders['delivery_distance_km']/15
        + (5-orders['restaurant_rating'])/4 + np.random.uniform(0, .8, n))
orders['cancelled'] = (risk >= risk.quantile(.77)).astype(int)
X = orders.drop(columns='cancelled')
y = orders['cancelled']
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

customers = pd.DataFrame({
    'monthly_orders': np.concatenate([np.random.randint(1,6,50), np.random.randint(10,16,50), np.random.randint(20,31,50)]),
    'avg_order_value': np.concatenate([np.random.uniform(100,250,50), np.random.uniform(300,500,50), np.random.uniform(600,1000,50)]).round(2),
    'avg_delivery_rating': np.concatenate([np.random.uniform(1,2,50), np.random.uniform(2.5,3.5,50), np.random.uniform(4,5,50)]).round(2)
})

def statistical_summary():
    for col in ['order_value', 'delivery_distance_km']:
        print('\nColumn:', col)
        print('Mean:', round(orders[col].mean(), 2))
        print('Median:', round(orders[col].median(), 2))
        print('Standard Deviation:', round(orders[col].std(), 2))
        skew = orders[col].skew()
        print('Skewness:', round(skew, 2))
        if skew > .5:
            print('Right skewed: some values are unusually high.')
        elif skew < -.5:
            print('Left skewed: some values are unusually low.')
        else:
            print('Approximately symmetrical: no strong skew.')

def predict_cancellation():
    try:
        value = float(input('Enter Order Value: '))
        distance = float(input('Enter Delivery Distance (km): '))
        rating = float(input('Enter Restaurant Rating (1-5): '))
        if not np.isfinite([value, distance, rating]).all():
            print('Error: Enter finite numeric values.')
            return
        if value <= 0 or distance <= 0:
            print('Error: Order value and distance must be positive.')
            return
        if not 1 <= rating <= 5:
            print('Error: Rating must be between 1 and 5.')
            return
        new_order = pd.DataFrame([[value, distance, rating]], columns=X.columns)
        prediction = model.predict(new_order)[0]
        probability = model.predict_proba(new_order)[0][1]
        print('High Cancellation Risk' if prediction == 1 else 'Low Cancellation Risk')
        print(f'Cancellation Probability: {probability*100:.2f}%')
    except ValueError:
        print('Error: Please enter valid numeric values.')

def customer_segmentation():
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled)
    print('\nCluster Counts:')
    print(pd.Series(labels).value_counts().sort_index().to_string())
    centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=customers.columns)
    centers.index.name = 'Cluster'
    print('\nCluster Centroids (original units):')
    print(centers.to_string(float_format=lambda x: f'{x:.2f}'))

if __name__ == '__main__':
    while True:
        print('\n' + '='*50)
        print('FOOD DELIVERY CUSTOMER INTELLIGENCE SYSTEM')
        print('='*50)
        print('1. View Statistical Summary')
        print('2. Predict Cancellation Risk for a New Order')
        print('3. Run Customer Segmentation')
        print('4. Exit')
        choice = input('Enter your choice: ')
        if choice == '1':
            statistical_summary()
        elif choice == '2':
            predict_cancellation()
        elif choice == '3':
            customer_segmentation()
        elif choice == '4':
            print('Thank you for using the system!')
            break
        else:
            print('Invalid choice. Enter 1 to 4.')
