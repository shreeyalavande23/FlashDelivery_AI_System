import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. LOAD & CLEAN
print("Loading Data...")
df = pd.read_csv('FoodDataset.csv')

# Standard Cleaning
for col in ['Type_of_order', 'Type_of_vehicle', 'Delivery_person_ID']:
    df[col] = df[col].str.strip()

# Remove invalid locations
df = df[(df['Restaurant_latitude'] != 0.0) & (df['Restaurant_longitude'] != 0.0)]
# Remove "Supersonic" outliers (Data Errors where speed > 100km/h)
# We assume min time is 10 mins
df = df[df['Delivery Time_taken(min)'] > 5] 

# 2. FEATURE ENGINEERING
print("Engineering Features...")

def get_dist(row):
    return geodesic((row['Restaurant_latitude'], row['Restaurant_longitude']),
                    (row['Delivery_location_latitude'], row['Delivery_location_longitude'])).km

df['distance_km'] = df.apply(get_dist, axis=1)

# Filter insane distances (e.g. > 50km for food delivery is an error)
df = df[df['distance_km'] < 50]

# 3. THE KILLER FEATURE: HYPER-LOCAL CONGESTION INDEX
print("🔥 Generating Congestion Index...")

# Step A: Cluster locations into 20 "Micro-Zones" (Neighborhoods)
coords = df[['Restaurant_latitude', 'Restaurant_longitude']]
kmeans = KMeans(n_clusters=20, random_state=42, n_init=10)
df['Zone_ID'] = kmeans.fit_predict(coords)

# Step B: Calculate "Real Speed" for each row
# Speed = Distance / Time
df['Real_Speed'] = df['distance_km'] / df['Delivery Time_taken(min)']

# Step C: Calculate "Average Speed" per Zone (The Congestion Score)
zone_speed_map = df.groupby('Zone_ID')['Real_Speed'].mean().to_dict()
df['Zone_Congestion_Score'] = df['Zone_ID'].map(zone_speed_map)

# Step D: Route Complexity (Manhattan/Haversine)
def get_manhattan(row):
    lat1, lon1 = row['Restaurant_latitude'], row['Restaurant_longitude']
    lat2, lon2 = row['Delivery_location_latitude'], row['Delivery_location_longitude']
    return (abs(lat1 - lat2) * 111) + (abs(lon1 - lon2) * 111 * np.cos(np.radians(lat1)))

df['complexity'] = df.apply(get_manhattan, axis=1) / (df['distance_km'] + 0.001)

# 4. ENCODE & TRAIN
print("Training Model...")
le_veh = LabelEncoder()
le_city = LabelEncoder() # Extract City First
df['City'] = df['Delivery_person_ID'].str.split('RES').str[0]

df['Vehicle_Enc'] = le_veh.fit_transform(df['Type_of_vehicle'])
df['City_Enc'] = le_city.fit_transform(df['City'])

features = ['distance_km', 'Zone_Congestion_Score', 'complexity', 
            'Delivery_person_Ratings', 'Vehicle_Enc', 'City_Enc']
X = df[features]
y = df['Delivery Time_taken(min)']

model = GradientBoostingRegressor(n_estimators=300, max_depth=6)
model.fit(X, y)

print("✅ Model Trained!")

# 5. SAVE ARTIFACTS
joblib.dump(model, 'model.pkl')
joblib.dump(kmeans, 'kmeans.pkl')
joblib.dump(zone_speed_map, 'zone_map.pkl') 
joblib.dump(le_veh, 'le_veh.pkl')
joblib.dump(le_city, 'le_city.pkl')
print("Files Saved.")