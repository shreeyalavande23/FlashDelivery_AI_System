import streamlit as st
import pandas as pd
import joblib
import numpy as np
import pydeck as pdk
import time

# ==========================================
# 1. SETUP & MODEL LOADING
# ==========================================
st.set_page_config(page_title="FlashDelivery AI Brain", layout="wide", page_icon="⚡")

@st.cache_resource
def load_all_assets():
    try:
        # Loading the intelligence files generated from FoodDataset.csv
        model = joblib.load('model.pkl')
        kmeans = joblib.load('kmeans.pkl')
        zone_map = joblib.load('zone_map.pkl')
        le_veh = joblib.load('le_veh.pkl')
        le_order = joblib.load('le_order.pkl')
        return model, kmeans, zone_map, le_veh, le_order
    except:
        return None, None, None, None, None

model, kmeans, zone_map, le_veh, le_order = load_all_assets()

def haversine_dist(lat1, lon1, lat2, lon2):
    R = 6371 
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1-a))

# ==========================================
# 2. NEON CYBERPUNK STYLING
# ==========================================
st.markdown("""
    <style>
    .stApp { background: radial-gradient(circle, #1b2735 0%, #090a0f 100%); color: white; }
    [data-testid="stSidebar"] { background-color: rgba(255, 255, 255, 0.05) !important; backdrop-filter: blur(15px); }
    .stat-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(0, 242, 254, 0.3);
        padding: 20px; border-radius: 15px; text-align: center;
    }
    .stat-value { font-size: 2.5rem; font-weight: 800; color: #00f2fe; margin: 0; }
    .stat-label { color: #ccc; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 3. SIDEBAR (INPUTS)
# ==========================================
with st.sidebar:
    st.title("🛰️ Fleet Control")
    age = st.number_input("Delivery Agent Age", 18, 50, 23)
    rating = st.slider("Agent Rating", 1.0, 5.0, 4.9)
    
    st.markdown("---")
    vehicle = st.selectbox("Vehicle Type", le_veh.classes_ if le_veh else ["scooter"])
    order_type = st.selectbox("Order Category", le_order.classes_ if le_order else ["Meal"])
    
    st.markdown("---")
    weather = st.select_slider("Weather Impact", ["Clear", "Rainy", "Stormy"])
    traffic = st.select_slider("Traffic Density", options=["Low", "Medium", "Jam"])

# ==========================================
# 4. MAIN UI (GEOSPATIAL & DISTANCE)
# ==========================================
st.title("⚡ FlashDelivery **Logistics AI**")
st.caption("Synchronized with Historical Delivery Dataset Patterns")

col_map, col_inputs = st.columns([2, 1])

with col_inputs:
    st.subheader("📍 Precise Geolocation")
    
    st.markdown("**Origin (Restaurant)**")
    r_lat = st.number_input("Lat", value=11.0007, format="%.4f")
    r_lon = st.number_input("Lon", value=76.9818, format="%.4f")
    
    st.markdown("**Destination (Customer)**")
    d_lat = st.number_input("Lat", value=11.1307, format="%.4f")
    d_lon = st.number_input("Lon", value=77.1118, format="%.4f")
    
    # Calculate base distance
    calc_dist = haversine_dist(r_lat, r_lon, d_lat, d_lon)
    
    st.markdown("---")
    st.subheader("📏 Distance Management")
    manual_mode = st.toggle("Enable Manual KM Input", value=False)
    
    if manual_mode:
        dist_km = st.number_input("Enter Distance manually (km)", value=calc_dist, format="%.2f")
    else:
        dist_km = calc_dist
        st.info(f"Calculated Distance: **{dist_km:.2f} km**")

    predict_btn = st.button("🚀 CALCULATE DELIVERY ETA", use_container_width=True)

with col_map:
    # Path Visualization (still uses coordinates)
    arc_data = pd.DataFrame([{"s": [r_lon, r_lat], "e": [d_lon, d_lat]}])
    view = pdk.ViewState(latitude=r_lat, longitude=r_lon, zoom=11, pitch=50)
    layer = pdk.Layer("ArcLayer", data=arc_data, get_source_position="s", get_target_position="e",
                      get_width=8, get_source_color=[0, 242, 254], get_target_color=[255, 0, 128])
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style="mapbox://styles/mapbox/navigation-night-v1"))

# ==========================================
# 5. PREDICTION LOGIC
# ==========================================
if predict_btn:
    if model:
        with st.spinner("🤖 AI processing historical city patterns..."):
            time.sleep(0.8)
            
            # 1. Zone Intelligence (Uses Restaurant Coordinates)
            zone_id = kmeans.predict([[r_lat, r_lon]])[0] if kmeans else 0
            zone_speed = zone_map.get(zone_id, 0.45) 
            
            # 2. Encodings
            v_idx = list(le_veh.classes_).index(vehicle)
            o_idx = list(le_order.classes_).index(order_type)
            
            # 3. Base Prediction
            # input: [Age, Rating, Distance, Vehicle, Order, ZoneSpeed]
            input_data = [[age, rating, dist_km, v_idx, o_idx, zone_speed]]
            raw_prediction = model.predict(input_data)[0]
            
            # 4. Multipliers
            w_mult = {"Clear": 1.0, "Rainy": 1.2, "Stormy": 1.4}[weather]
            t_mult = {"Low": 0.85, "Medium": 1.0, "Jam": 1.3}[traffic]
            
            final_eta = raw_prediction * w_mult * t_mult

            # --- RESULTS HUD ---
            st.markdown("---")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="stat-card"><p class="stat-label">AI Predicted ETA</p><p class="stat-value">{int(final_eta)} min</p></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="stat-card"><p class="stat-label">Zone Congestion</p><p class="stat-value" style="color:#ff0080;">{int(zone_speed*100)}%</p></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="stat-card"><p class="stat-label">Reliability</p><p class="stat-value" style="color:#fbc02d;">High</p></div>', unsafe_allow_html=True)
            
            st.info(f"💡 **Analysis:** Model used **{dist_km:.2f} km** for calculation in Zone **{zone_id}**.")
    else:
        st.error("Model files not found. Ensure .pkl files are available.")