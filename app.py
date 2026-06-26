import streamlit as st
import joblib
import pandas as pd

# Load the model and encoders
model = joblib.load('traffic_model.pkl')
le_city = joblib.load('le_city.pkl')
le_area = joblib.load('le_area.pkl')
le_day = joblib.load('le_day.pkl')

# Region names and their numbers
region_names = {
    "Ahafo Region": 0, "Ashanti Region": 1, "Bono Region": 2,
    "Bono East Region": 3, "Central Region": 4, "Eastern Region": 5,
    "Greater Accra Region": 6, "North East Region": 7, "Northern Region": 8,
    "Oti Region": 9, "Savannah Region": 10, "Upper East Region": 11,
    "Upper West Region": 12, "Volta Region": 13, "Western Region": 14,
    "Western North Region": 15
}

# Cities per region
region_cities = {
    0: ['Bechem', 'Duayaw Nkwanta', 'Goaso', 'Hwidiem', 'Mim'],
    1: ['Ejisu', 'Konongo', 'Kumasi', 'Mampong', 'Obuasi'],
    2: ['Berekum', 'Dormaa Ahenkro', 'Fiapre', 'Sunyani', 'Wamfie'],
    3: ['Atebubu', 'Kintampo', 'Nkoranza', 'Prang', 'Techiman'],
    4: ['Agona Swedru', 'Assin Fosu', 'Cape Coast', 'Mankessim', 'Winneba'],
    5: ['Akosombo', 'Asamankese', 'Koforidua', 'Nkawkaw', 'Suhum'],
    6: ['Accra', 'Adenta', 'Kasoa', 'Madina', 'Tema'],
    7: ['Bunkpurugu', 'Gambaga', 'Langbinsi', 'Nakpanduri', 'Nalerigu'],
    8: ['Gushegu', 'Savelugu', 'Tamale', 'Walewale', 'Yendi'],
    9: ['Dambai', 'Jasikan', 'Kadjebi', 'Kete Krachi'],
    10: ['Bole', 'Busunu', 'Daboya', 'Damongo', 'Salaga'],
    11: ['Bawku', 'Bolgatanga', 'Navrongo', 'Pusiga', 'Zuarungu'],
    12: ['Jirapa', 'Lawra', 'Nandom', 'Tumu', 'Wa'],
    13: ['Aflao', 'Ho', 'Hohoe', 'Keta', 'Sogakope'],
    14: ['Axim', 'Sekondi', 'Shama', 'Takoradi', 'Tarkwa'],
    15: ['Akontombra', 'Bibiani', 'Juaboso', 'Sefwi Bekwai', 'Sefwi Wiawso']
}

# Exact road names from the dataset
city_roads = {
    'Accra': ['Accra-High Street', 'Accra Ring Road', 'Accra Main Road', 'Accra Central Avenue', 'Accra Bypass'],
    'Adenta': ['Adenta Ring Road', 'Adenta Main Road', 'Adenta-High Street'],
    'Aflao': ['Aflao Main Road', 'Aflao Central Avenue', 'Aflao Bypass'],
    'Agona Swedru': ['Agona Swedru-High Street', 'Agona Swedru Central Avenue', 'Agona Swedru Main Road'],
    'Akontombra': ['Akontombra-High Street', 'Akontombra Ring Road', 'Akontombra Bypass'],
    'Akosombo': ['Akosombo-High Street'],
    'Asamankese': ['Asamankese Main Road', 'Asamankese Ring Road', 'Asamankese-High Street'],
    'Assin Fosu': ['Assin Fosu Main Road', 'Assin Fosu Ring Road', 'Assin Fosu Bypass'],
    'Atebubu': ['Atebubu Bypass', 'Atebubu Central Avenue', 'Atebubu Main Road', 'Atebubu Ring Road', 'Atebubu-High Street'],
    'Axim': ['Axim Bypass', 'Axim-High Street', 'Axim Ring Road', 'Axim Central Avenue', 'Axim Main Road'],
    'Bawku': ['Bawku Ring Road', 'Bawku Central Avenue', 'Bawku Bypass', 'Bawku Main Road'],
    'Bechem': ['Bechem Bypass', 'Bechem Central Avenue', 'Bechem Ring Road'],
    'Berekum': ['Berekum-High Street', 'Berekum Ring Road', 'Berekum Bypass'],
    'Bibiani': ['Bibiani Bypass', 'Bibiani-High Street', 'Bibiani Ring Road', 'Bibiani Main Road', 'Bibiani Central Avenue'],
    'Bole': ['Bole Ring Road', 'Bole Central Avenue'],
    'Bolgatanga': ['Bolgatanga Ring Road', 'Bolgatanga-High Street', 'Bolgatanga Main Road'],
    'Bunkpurugu': ['Bunkpurugu-High Street', 'Bunkpurugu Ring Road', 'Bunkpurugu Main Road'],
    'Busunu': ['Busunu Central Avenue', 'Busunu Ring Road'],
    'Cape Coast': ['Cape Coast Bypass', 'Cape Coast Main Road', 'Cape Coast-High Street'],
    'Daboya': ['Daboya Ring Road', 'Daboya Main Road', 'Daboya Bypass', 'Daboya Central Avenue'],
    'Dambai': ['Dambai Main Road'],
    'Damongo': ['Damongo-High Street', 'Damongo Ring Road', 'Damongo Main Road', 'Damongo Bypass'],
    'Dormaa Ahenkro': ['Dormaa Ahenkro-High Street', 'Dormaa Ahenkro Central Avenue'],
    'Duayaw Nkwanta': ['Duayaw Nkwanta Bypass', 'Duayaw Nkwanta Main Road', 'Duayaw Nkwanta Ring Road', 'Duayaw Nkwanta-High Street'],
    'Ejisu': ['Ejisu Bypass', 'Ejisu Central Avenue', 'Ejisu Ring Road', 'Ejisu Main Road'],
    'Fiapre': ['Fiapre-High Street', 'Fiapre Ring Road', 'Fiapre Main Road', 'Fiapre Bypass'],
    'Gambaga': ['Gambaga Central Avenue', 'Gambaga Ring Road', 'Gambaga Bypass', 'Gambaga Main Road'],
    'Goaso': ['Goaso-High Street', 'Goaso Ring Road', 'Goaso Main Road', 'Goaso Bypass'],
    'Gushegu': ['Gushegu Central Avenue', 'Gushegu Ring Road'],
    'Ho': ['Ho Central Avenue', 'Ho Ring Road', 'Ho-High Street', 'Ho Main Road'],
    'Hohoe': ['Hohoe Bypass', 'Hohoe Central Avenue'],
    'Hwidiem': ['Hwidiem Central Avenue', 'Hwidiem Bypass', 'Hwidiem Main Road'],
    'Jasikan': ['Jasikan Bypass', 'Jasikan Central Avenue', 'Jasikan Main Road'],
    'Jirapa': ['Jirapa-High Street', 'Jirapa Ring Road', 'Jirapa Central Avenue', 'Jirapa Main Road'],
    'Juaboso': ['Juaboso-High Street', 'Juaboso Ring Road', 'Juaboso Main Road', 'Juaboso Central Avenue', 'Juaboso Bypass'],
    'Kadjebi': ['Kadjebi Main Road', 'Kadjebi Ring Road', 'Kadjebi-High Street'],
    'Kasoa': ['Kasoa Central Avenue', 'Kasoa Bypass', 'Kasoa Ring Road'],
    'Keta': ['Keta-High Street', 'Keta Ring Road', 'Keta Main Road'],
    'Kete Krachi': ['Kete Krachi Central Avenue', 'Kete Krachi Ring Road', 'Kete Krachi-High Street', 'Kete Krachi Bypass'],
    'Kintampo': ['Kintampo Central Avenue', 'Kintampo Ring Road', 'Kintampo Main Road', 'Kintampo Bypass'],
    'Koforidua': ['Koforidua Central Avenue', 'Koforidua Ring Road'],
    'Konongo': ['Konongo Bypass', 'Konongo Central Avenue', 'Konongo-High Street'],
    'Kumasi': ['Kumasi-High Street', 'Kumasi Bypass', 'Kumasi Main Road'],
    'Langbinsi': ['Langbinsi Bypass', 'Langbinsi Central Avenue', 'Langbinsi-High Street'],
    'Lawra': ['Lawra-High Street', 'Lawra Main Road'],
    'Madina': ['Madina Bypass', 'Madina Central Avenue'],
    'Mampong': ['Mampong Central Avenue', 'Mampong-High Street'],
    'Mankessim': ['Mankessim Ring Road', 'Mankessim Main Road', 'Mankessim Central Avenue'],
    'Mim': ['Mim Bypass', 'Mim-High Street', 'Mim Ring Road', 'Mim Main Road'],
    'Nakpanduri': ['Nakpanduri Ring Road', 'Nakpanduri Central Avenue', 'Nakpanduri Bypass'],
    'Nalerigu': ['Nalerigu Bypass', 'Nalerigu Central Avenue', 'Nalerigu Main Road'],
    'Nandom': ['Nandom Bypass', 'Nandom Main Road'],
    'Navrongo': ['Navrongo-High Street', 'Navrongo Ring Road', 'Navrongo Main Road'],
    'Nkawkaw': ['Nkawkaw Central Avenue', 'Nkawkaw Bypass', 'Nkawkaw-High Street', 'Nkawkaw Ring Road'],
    'Nkoranza': ['Nkoranza-High Street', 'Nkoranza Main Road', 'Nkoranza Bypass'],
    'Obuasi': ['Obuasi Main Road', 'Obuasi-High Street', 'Obuasi Ring Road', 'Obuasi Bypass'],
    'Prang': ['Prang-High Street', 'Prang Bypass', 'Prang Main Road', 'Prang Ring Road'],
    'Pusiga': ['Pusiga Bypass', 'Pusiga Central Avenue', 'Pusiga Main Road', 'Pusiga Ring Road'],
    'Salaga': ['Salaga Main Road', 'Salaga Bypass'],
    'Savelugu': ['Savelugu Central Avenue', 'Savelugu Bypass', 'Savelugu-High Street'],
    'Sefwi Bekwai': ['Sefwi Bekwai Central Avenue', 'Sefwi Bekwai-High Street'],
    'Sefwi Wiawso': ['Sefwi Wiawso Bypass', 'Sefwi Wiawso Ring Road', 'Sefwi Wiawso Central Avenue'],
    'Sekondi': ['Sekondi Central Avenue', 'Sekondi-High Street', 'Sekondi Ring Road', 'Sekondi Main Road', 'Sekondi Bypass'],
    'Shama': ['Shama Bypass', 'Shama Central Avenue', 'Shama Ring Road'],
    'Sogakope': ['Sogakope-High Street', 'Sogakope Main Road', 'Sogakope Bypass'],
    'Suhum': ['Suhum Main Road', 'Suhum Ring Road', 'Suhum Central Avenue', 'Suhum-High Street', 'Suhum Bypass'],
    'Sunyani': ['Sunyani Main Road', 'Sunyani Bypass', 'Sunyani Central Avenue'],
    'Takoradi': ['Takoradi-High Street', 'Takoradi Main Road'],
    'Tamale': ['Tamale Ring Road', 'Tamale Main Road', 'Tamale Central Avenue', 'Tamale Bypass'],
    'Tarkwa': ['Tarkwa Ring Road', 'Tarkwa-High Street', 'Tarkwa Bypass'],
    'Techiman': ['Techiman Bypass', 'Techiman Central Avenue', 'Techiman Ring Road'],
    'Tema': ['Tema Main Road', 'Tema-High Street', 'Tema Ring Road'],
    'Tumu': ['Tumu Main Road', 'Tumu Bypass', 'Tumu Ring Road', 'Tumu Central Avenue', 'Tumu-High Street'],
    'Wa': ['Wa-High Street', 'Wa Ring Road', 'Wa Central Avenue', 'Wa Bypass'],
    'Walewale': ['Walewale Central Avenue', 'Walewale Bypass'],
    'Wamfie': ['Wamfie-High Street', 'Wamfie Central Avenue'],
    'Winneba': ['Winneba Bypass', 'Winneba Main Road', 'Winneba Ring Road'],
    'Yendi': ['Yendi Main Road', 'Yendi-High Street', 'Yendi Ring Road'],
    'Zuarungu': ['Zuarungu Central Avenue', 'Zuarungu Ring Road', 'Zuarungu-High Street', 'Zuarungu Bypass'],
}

# Weather mapping
weather_map = {"Sunny": 0, "Rainy": 1, "Windy": 2}

# Weekend days
weekend_days = ["Saturday", "Sunday"]

st.title("🚦 GHANA TRAFFIC FLOW PREDICTOR (Learning Project)🚦")
st.caption("©BASS CLEF")
st.caption("⚠️Disclaimer: The machine learning model was trained on synthetic data for learning purposes. Predictions are NOT reliable for real-world traffic decisions. Thank you🤝")

st.write("Fill in the details below to predict traffic level.")

# Region
region_name = st.selectbox("Region", list(region_names.keys()))
region = region_names[region_name]

# City (filtered by region)
cities = region_cities[region]
city = st.selectbox("City", cities)

# Area/Road (filtered by city)
roads = city_roads.get(city, [])
area_or_road = st.selectbox("Area or Road", roads)

# Day
day = st.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
day_of_week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day)

# Auto-detect weekend
is_weekend = 1 if day in weekend_days else 0
st.info(f"🗓️ Weekend: {'Yes' if is_weekend else 'No'} (auto-detected from day)")

# Hour
hour_labels = [
    "12:00 AM", "1:00 AM", "2:00 AM", "3:00 AM", "4:00 AM", "5:00 AM",
    "6:00 AM", "7:00 AM", "8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
    "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM", "4:00 PM", "5:00 PM",
    "6:00 PM", "7:00 PM", "8:00 PM", "9:00 PM", "10:00 PM", "11:00 PM"
]
hour_label = st.selectbox("Hour of Day", hour_labels, index=8)
hour_of_day = hour_labels.index(hour_label)
# Public holiday
is_public_holiday = 1 if st.selectbox("Is it a Public Holiday?", ["No", "Yes"]) == "Yes" else 0

# Special event
is_special_event = 1 if st.selectbox("Is there a Special Event?", ["No", "Yes"]) == "Yes" else 0
type_of_event = 1 if is_special_event else 0

# Weather
weather_label = st.selectbox("Weather Type", ["Sunny", "Rainy", "Windy"])
weather_type = weather_map[weather_label]

# Predict
if st.button("Predict Traffic"):
    city_encoded = le_city.transform([city])[0]
    area_encoded = le_area.transform([area_or_road])[0]
    day_encoded = le_day.transform([day])[0]

    input_data = pd.DataFrame([[region, city_encoded, area_encoded, day_encoded,
                                 day_of_week, hour_of_day, is_weekend,
                                 is_public_holiday, is_special_event,
                                 type_of_event, weather_type]],
                               columns=['region', 'city', 'area_or_road', 'day',
                                        'day_of_week', 'hour_of_day', 'is_weekend',
                                        'is_public_holiday', 'is_special_event',
                                        'type_of_event', 'weather_type'])

    prediction = model.predict(input_data)[0]

    st.subheader(f"Predicted Traffic Level: {prediction}")

    if prediction == "Low":
        st.success("🟢 Low Traffic — Road is clear!")
    elif prediction == "Normal":
        st.info("🔵 Normal Traffic — Moderate flow.")
    elif prediction == "High":
        st.warning("🟠 High Traffic — Expect some delays.")
    elif prediction == "Severe":
        st.error("🔴 Severe Traffic — Very congested!")



