# Somalia Vegetation Intelligence

A Streamlit research dashboard for satellite-based assessment of vegetation health, seasonal variability and long-term NDVI trends across Somalia (2001–2025).

## Architecture
- Google Earth Engine: satellite data and geospatial processing.
- Streamlit: interactive dashboard and controls.
- Folium: interactive maps using Earth Engine map tiles.
- Plotly: national NDVI time-series charts.

## Data
- MODIS Terra Vegetation Indices: `MODIS/061/MOD13Q1`.
- Country boundary: `USDOS/LSIB_SIMPLE/2017`, filtered to Somalia.

All imagery and spatial calculations are performed in Google Earth Engine; no satellite imagery is downloaded for local processing.

## Setup
Use Python 3.10 or later.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Earth Engine authentication
1. Select an active Google Cloud project with Earth Engine access.
2. Enable the Earth Engine API and register the Cloud project with Earth Engine as required.
3. Create a service account and grant it the required Earth Engine access.
4. Create a JSON key for the service account.
5. Add the following in Streamlit Community Cloud → App settings → Secrets:

```toml
GEE_PROJECT = "your-google-cloud-project-id"
GEE_SERVICE_ACCOUNT_JSON = '''
{ ... complete service-account JSON content ... }
'''
```

Replace the placeholder with the complete JSON content. Never commit service-account keys to GitHub or share them in chat.

## Deploy
1. Push the repository to GitHub.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Create an app using this repository, branch `main`, entrypoint `app.py`.
4. Add the Earth Engine secrets above.
5. Deploy.

## Analysis definitions
- Time range: 2001–2025; seasonal reference period: 2001–2020.
- NDVI scaling: 0.0001.
- QA screen: MOD13Q1 DetailedQA bits 0–1 equal zero.
- Seasons: Gu (Apr–Jun), Deyr (Oct–Dec), Jilaal (Jan–Mar), Hagaa (Jul–Sep).
- Seasonal anomaly: selected-year seasonal median minus the same-season 2001–2020 median.
- NDVI screening threshold: 0.20; negative anomaly screening threshold: −0.10.
- Trend: pixel-level linear fit of annual median NDVI against calendar year; at least 15 valid annual observations.
- Area summaries: approximate, using a 5 km analysis scale.

## Interpretation limitations
NDVI is a vegetation greenness/activity indicator, not a direct measure of drought, crop failure, production, land degradation or food insecurity. Calendar-based season definitions are approximate. Linear trend slopes are descriptive and are not statistical significance tests. Area estimates are sensitive to projection, masking and analysis scale.
