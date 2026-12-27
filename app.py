import json
from datetime import datetime
import ee
import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title='Somalia Vegetation Intelligence', page_icon='🌿', layout='wide')
START_YEAR, END_YEAR = 2001, 2025
BASELINE_START, BASELINE_END = 2001, 2020
NDVI_THRESHOLD, ANOMALY_THRESHOLD = 0.20, -0.10
ANALYSIS_SCALE, NDVI_SCALE_FACTOR = 5000, 0.0001
SEASONS = {'Gu': (4, 6), 'Deyr': (10, 12), 'Jilaal': (1, 3), 'Hagaa': (7, 9)}
NDVI_PALETTE = ['8c510a','d8b365','f6e8c3','c7eae5','5ab4ac','01665e']
ANOMALY_PALETTE = ['b2182b','ef8a62','f7f7f7','a6dba0','1b7837']
TREND_PALETTE = ['b2182b','ef8a62','f7f7f7','a6dba0','1b7837']

def initialize_ee():
    try:
        raw = st.secrets['GEE_SERVICE_ACCOUNT_JSON']
        project = st.secrets['GEE_PROJECT']
        info = json.loads(raw)
        credentials = ee.ServiceAccountCredentials(info['client_email'], key_data=info['private_key'])
        ee.Initialize(credentials=credentials, project=project)
    except Exception as exc:
        st.error('Earth Engine authentication failed. Configure GEE_PROJECT and GEE_SERVICE_ACCOUNT_JSON in Streamlit Secrets. ' + str(exc))
        st.stop()

def prepare_modis(image):
    ndvi = image.select('NDVI').multiply(NDVI_SCALE_FACTOR).rename('NDVI')
    good = image.select('DetailedQA').bitwiseAnd(3).eq(0)
    return ndvi.updateMask(good).copyProperties(image, ['system:time_start'])

def get_assets():
    fc = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017').filter(ee.Filter.eq('country_na','Somalia'))
    geom = fc.geometry()
    collection = ee.ImageCollection('MODIS/061/MOD13Q1').filterDate(f'{START_YEAR}-01-01',f'{END_YEAR+1}-01-01').filterBounds(geom).map(prepare_modis)
    return fc, geom, collection

def seasonal_image(collection, geom, year, season):
    sm, em = SEASONS[season]
    start = ee.Date.fromYMD(int(year), sm, 1)
    end = ee.Date.fromYMD(int(year), em, 1).advance(1,'month')
    subset = collection.filterDate(start,end)
    return subset.median().rename('NDVI').clip(geom), subset.size()

def seasonal_baseline(collection, geom, season):
    sm, em = SEASONS[season]
    years = ee.List.sequence(BASELINE_START,BASELINE_END)
    def image_for_year(y):
        start = ee.Date.fromYMD(ee.Number(y),sm,1)
        end = ee.Date.fromYMD(ee.Number(y),em,1).advance(1,'month')
        return collection.filterDate(start,end).median().rename('NDVI')
    return ee.ImageCollection.fromImages(years.map(image_for_year)).median().clip(geom)

def region_mean(image, geom, band):
    return image.select(band).reduceRegion(ee.Reducer.mean(),geom,ANALYSIS_SCALE,maxPixels=1e13,tileScale=4).get(band).getInfo()

def area_km2(mask, geom):
    area = ee.Image.pixelArea().divide(1e6).updateMask(mask).rename('area')
    value = area.reduceRegion(ee.Reducer.sum(),geom,ANALYSIS_SCALE,maxPixels=1e13,tileScale=4).get('area').getInfo()
    return 0.0 if value is None else value

def add_ee_layer(m, image, vis, name):
    url = ee.Image(image).getMapId(vis)['tile_fetcher'].url_format
    folium.TileLayer(tiles=url,attr='Google Earth Engine',name=name,overlay=True,control=True).add_to(m)

def add_map_legend(m, title, colors, left_label, right_label, note=None):
    gradient = ','.join(c if c.startswith('#') else f'#{c}' for c in colors)
    note_html = f'<div style="margin-top:5px;color:#52616b;font-size:11px">{note}</div>' if note else ''
    legend_html = f"""
    <div style="position:fixed;bottom:28px;left:48px;z-index:9999;background:rgba(255,255,255,.96);
    padding:10px 12px;border:1px solid #cbd5d1;border-radius:8px;box-shadow:0 1px 5px rgba(0,0,0,.18);
    width:245px;font-family:Arial,sans-serif;color:#20312a">
      <div style="font-size:12px;font-weight:700;margin-bottom:7px">{title}</div>
      <div style="height:12px;border-radius:4px;background:linear-gradient(to right,{gradient})"></div>
      <div style="display:flex;justify-content:space-between;font-size:11px;margin-top:5px">
        <span>{left_label}</span><span>{right_label}</span>
      </div>{note_html}
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))

@st.cache_data(ttl=3600,show_spinner='Calculating seasonal time series in Earth Engine…')
def seasonal_series(season):
    sm, em = SEASONS[season]
    geom = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017').filter(ee.Filter.eq('country_na','Somalia')).geometry()
    source = ee.ImageCollection('MODIS/061/MOD13Q1').filterBounds(geom).map(prepare_modis)
    def make_feature(y):
        start = ee.Date.fromYMD(y,sm,1)
        end = ee.Date.fromYMD(y,em,1).advance(1,'month')
        img = source.filterDate(start,end).median().rename('NDVI')
        mean = img.reduceRegion(ee.Reducer.mean(),geom,ANALYSIS_SCALE,maxPixels=1e13,tileScale=4).get('NDVI')
        return ee.Feature(None,{'year':y,'mean_ndvi':mean})
    fc = ee.FeatureCollection(ee.List.sequence(START_YEAR,END_YEAR).map(make_feature))
    return pd.DataFrame([{'Year':f['properties']['year'],'Mean NDVI':f['properties'].get('mean_ndvi')} for f in fc.getInfo()['features']])

initialize_ee()
somalia_fc, somalia, modis = get_assets()
THEMES = {
    'Forest': {'bg':'#f3f7f3','panel':'#ffffff','sidebar':'#e8f0e8','text':'#173b2b','muted':'#587064','accent':'#218653','border':'#d5e4d8','metric':'#edf6ef'},
    'Ocean': {'bg':'#f1f6fb','panel':'#ffffff','sidebar':'#e5eef7','text':'#15334b','muted':'#58738a','accent':'#1677b8','border':'#d2e1ed','metric':'#eaf4fb'},
    'Sand': {'bg':'#faf6ef','panel':'#fffdf8','sidebar':'#f0e8d9','text':'#4b3825','muted':'#806b50','accent':'#b77932','border':'#e8dcc8','metric':'#f7efe2'},
    'Midnight': {'bg':'#101a22','panel':'#172630','sidebar':'#14212b','text':'#e7f1f5','muted':'#a6bac4','accent':'#50c5a5','border':'#2d4653','metric':'#1c303b'}
}
with st.sidebar:
    st.header('Display settings')
    theme_name = st.selectbox('Colour theme', list(THEMES), index=0)
theme = THEMES[theme_name]
st.markdown(f"""
<style>
:root{{--app-bg:{theme['bg']};--panel:{theme['panel']};--sidebar:{theme['sidebar']};--ink:{theme['text']};--muted:{theme['muted']};--accent:{theme['accent']};--line:{theme['border']};--metric:{theme['metric']}}}
.stApp{{background:var(--app-bg);color:var(--ink)}}
[data-testid="stHeader"]{{background:transparent}}
.block-container{{max-width:1600px;padding-top:1.5rem;padding-bottom:3rem}}
section[data-testid="stSidebar"]{{background:var(--sidebar);border-right:1px solid var(--line)}}
section[data-testid="stSidebar"] *{{color:var(--ink)}}
h1,h2,h3,h4,p,label,span,div{{color:inherit}}
h1{{font-weight:800;letter-spacing:-.035em}}
h2,h3{{letter-spacing:-.02em}}
[data-testid="stMetric"]{{background:var(--metric);border:1px solid var(--line);padding:18px 18px;border-radius:16px;min-height:118px;box-shadow:0 5px 18px rgba(25,50,40,.055)}}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{{color:var(--muted)!important;font-weight:650!important;font-size:.86rem!important}}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] div{{color:var(--ink)!important;font-weight:800!important;font-size:1.8rem!important}}
[data-testid="stTabs"]{{border-bottom:1px solid var(--line)}}
[data-testid="stTabs"] button{{font-weight:650;padding-top:.8rem;padding-bottom:.8rem}}
[data-testid="stTabs"] button[aria-selected="true"]{{color:var(--accent)!important;border-bottom-color:var(--accent)!important}}
.stButton>button,.stDownloadButton>button{{border-radius:10px;border:1px solid var(--accent);font-weight:650;transition:all .18s ease}}
.stButton>button:hover,.stDownloadButton>button:hover{{border-color:var(--accent);color:var(--accent);transform:translateY(-1px)}}
div[data-testid="stAlert"]{{border-radius:13px}}
div[data-testid="stVerticalBlockBorderWrapper"]{{border-radius:16px}}
hr{{border-color:var(--line)}}
[data-testid="stSelectbox"]>div>div,[data-testid="stMultiSelect"]>div>div{{border-radius:10px}}
.hero-panel{{background:linear-gradient(115deg,{theme['panel']} 0%,{theme['metric']} 100%);border:1px solid var(--line);border-radius:20px;padding:22px 26px;margin:0 0 22px 0;box-shadow:0 8px 24px rgba(25,50,40,.045)}}
.hero-brand{{display:flex;align-items:center;gap:24px;min-height:150px}}
.somalia-mark{{width:112px;min-width:112px;height:142px;display:flex;align-items:center;justify-content:center;padding:8px;border-radius:18px;background:var(--metric);border:1px solid var(--line)}}
.somalia-mark svg{{width:100%;height:100%;filter:drop-shadow(0 5px 8px rgba(18,90,54,.18))}}
.hero-copy{{min-width:0}}
.hero-copy h1{{font-size:clamp(1.65rem,3vw,2.45rem);line-height:1.12;color:var(--ink)}}
@media(max-width:640px){{.hero-brand{{align-items:flex-start;gap:14px}}.somalia-mark{{width:70px;min-width:70px;height:100px;padding:5px}}.hero-panel{{padding:16px}}}}

.hero-kicker{{font-size:.76rem;text-transform:uppercase;letter-spacing:.13em;font-weight:800;color:var(--accent);margin-bottom:8px}}
.hero-subtitle{{color:var(--muted);font-size:1rem;margin-top:6px}}
.hero-meta{{display:inline-block;background:var(--metric);border:1px solid var(--line);padding:6px 10px;border-radius:999px;font-size:.78rem;color:var(--muted);margin:12px 6px 0 0}}
</style>
""",unsafe_allow_html=True)
st.markdown("""
<div class="hero-panel">
  <div class="hero-brand">
    <div class="somalia-mark" aria-label="Stylised map silhouette of Somalia">
      <svg viewBox="0 0 568 668" role="img" aria-hidden="true" preserveAspectRatio="xMidYMid meet"><path d="M 511 58 L 503 58 L 489 52 L 485 53 L 481 57 L 480 62 L 468 72 L 455 73 L 453 76 L 450 74 L 438 75 L 428 82 L 408 86 L 400 86 L 398 84 L 386 84 L 369 91 L 359 90 L 352 92 L 343 89 L 337 89 L 331 91 L 309 105 L 300 108 L 291 108 L 286 105 L 267 106 L 264 104 L 259 104 L 244 116 L 236 116 L 226 122 L 220 128 L 205 129 L 197 127 L 186 117 L 180 114 L 178 109 L 151 80 L 148 79 L 146 76 L 142 78 L 131 98 L 132 110 L 141 139 L 150 143 L 153 146 L 152 159 L 158 171 L 173 174 L 188 185 L 316 223 L 376 224 L 236 359 L 179 360 L 171 365 L 160 367 L 154 370 L 151 373 L 149 379 L 141 385 L 127 392 L 113 394 L 99 401 L 91 411 L 53 446 L 52 621 L 83 648 L 121 606 L 126 596 L 137 587 L 144 585 L 146 581 L 152 577 L 179 549 L 185 547 L 220 512 L 241 497 L 260 492 L 326 436 L 369 389 L 373 378 L 398 346 L 403 338 L 403 333 L 405 329 L 419 311 L 421 295 L 443 254 L 452 243 L 448 238 L 449 231 L 458 222 L 462 222 L 466 218 L 480 191 L 495 171 L 494 160 L 498 151 L 498 143 L 495 138 L 507 119 L 507 112 L 503 105 L 503 102 L 505 97 L 511 90 L 506 89 L 503 86 L 503 84 L 505 81 L 507 69 L 513 60 Z" fill="#005b43" stroke="#b8ed9c" stroke-width="3" stroke-linejoin="round"/></svg>
    </div>
    <div class="hero-copy">
      <div class="hero-kicker">Earth observation · Somalia · 2001–2025</div>
      <h1 style="margin:0">Somalia Vegetation Intelligence</h1>
      <div class="hero-subtitle">A national satellite monitoring workspace for vegetation health, seasonal variability and long-term NDVI trends.</div>
      <span class="hero-meta">Google Earth Engine</span><span class="hero-meta">MODIS MOD13Q1 · Collection 6.1</span><span class="hero-meta">25-year study period</span>
    </div>
  </div>
</div>
""",unsafe_allow_html=True)
with st.sidebar:
    st.header('Analysis controls')
    year = st.selectbox('Analysis year',list(range(END_YEAR,START_YEAR-1,-1)))
    season = st.selectbox('Season',list(SEASONS))
    map_type = st.selectbox('Map layer',['Seasonal NDVI','NDVI anomaly','Low NDVI screening','Negative anomaly'])
    show_trend = st.checkbox('Overlay long-term vegetation trend',False)
    st.divider()
    st.write(f'Study period: {START_YEAR}–{END_YEAR}')
    st.write(f'Seasonal baseline: {BASELINE_START}–{BASELINE_END}')
    st.write(f'Analysis scale: {ANALYSIS_SCALE:,} m')
    st.write('Low NDVI screen: < 0.20 | Negative anomaly: < -0.10')
season_img, obs_obj = seasonal_image(modis,somalia,year,season)
baseline = seasonal_baseline(modis,somalia,season)
anomaly = season_img.subtract(baseline).rename('NDVI_anomaly')
low_mask = season_img.lt(NDVI_THRESHOLD).selfMask()
negative_mask = anomaly.lt(ANOMALY_THRESHOLD).selfMask()
with st.spinner('Calculating national indicators in Earth Engine…'):
    mean_ndvi = region_mean(season_img,somalia,'NDVI')
    mean_anomaly = region_mean(anomaly,somalia,'NDVI_anomaly')
    low_area = area_km2(season_img.lt(NDVI_THRESHOLD),somalia)
    negative_area = area_km2(anomaly.lt(ANOMALY_THRESHOLD),somalia)
    obs = obs_obj.getInfo()
c1,c2,c3,c4 = st.columns(4)
c1.metric('Mean seasonal NDVI','N/A' if mean_ndvi is None else f'{mean_ndvi:.3f}')
c2.metric('Mean NDVI anomaly','N/A' if mean_anomaly is None else f'{mean_anomaly:+.3f}')
c3.metric('Low-NDVI area',f'{low_area:,.0f} km²')
c4.metric('Seasonal observations',f'{obs:,}')
overview, seasonal_tab, trend_tab, method_tab = st.tabs(['Overview & map','Seasonal analysis','Long-term trends','Methodology'])
with overview:
    left,right = st.columns([1.7,1])
    with left:
        st.subheader(f'{season} vegetation conditions · {year}')
        m = folium.Map(location=[5.2,46.2],zoom_start=6,tiles='OpenStreetMap',control_scale=True)
        boundary_layer = folium.GeoJson(somalia_fc.getInfo(),name='Somalia boundary',style_function=lambda f:{'color':'#26352a','weight':1.8,'fillOpacity':0}).add_to(m)
        # Fit the initial view to the national boundary so Somalia fills the map panel.
        m.fit_bounds(boundary_layer.get_bounds(), padding=(24,24), max_zoom=7)
        if map_type == 'Seasonal NDVI': add_ee_layer(m,season_img,{'min':0,'max':0.8,'palette':NDVI_PALETTE},'Seasonal NDVI')
        elif map_type == 'NDVI anomaly': add_ee_layer(m,anomaly,{'min':-0.3,'max':0.3,'palette':ANOMALY_PALETTE},'Seasonal NDVI anomaly')
        elif map_type == 'Low NDVI screening': add_ee_layer(m,low_mask,{'min':0,'max':1,'palette':['e31a1c']},'NDVI below 0.20')
        else: add_ee_layer(m,negative_mask,{'min':0,'max':1,'palette':['b2182b']},'Anomaly below -0.10')
        if map_type == 'Seasonal NDVI':
            add_map_legend(m,'Seasonal NDVI',NDVI_PALETTE,'Lower greenness','Higher greenness','NDVI scale: 0.0 to 0.8')
        elif map_type == 'NDVI anomaly':
            add_map_legend(m,'Seasonal NDVI anomaly',ANOMALY_PALETTE,'Below baseline','Above baseline','Anomaly range: -0.30 to +0.30')
        elif map_type == 'Low NDVI screening':
            add_map_legend(m,'Low NDVI screening',['#e31a1c','#e31a1c'],'Not screened','NDVI < 0.20','Red pixels meet the low-NDVI threshold')
        else:
            add_map_legend(m,'Negative NDVI anomaly',['#b2182b','#b2182b'],'Not screened','Anomaly < -0.10','Red pixels meet the negative-anomaly threshold')
        if show_trend:
            ys = ee.List.sequence(START_YEAR,END_YEAR)
            def pair(y):
                annual = modis.filter(ee.Filter.calendarRange(y,y,'year')).median().rename('NDVI').toFloat()
                return ee.Image.constant(y).rename('year').toFloat().addBands(annual)
            coll = ee.ImageCollection.fromImages(ys.map(pair))
            fit = coll.select(['year','NDVI']).reduce(ee.Reducer.linearFit())
            slope = fit.select('scale').updateMask(coll.select('NDVI').count().gte(15)).clip(somalia)
            add_ee_layer(m,slope,{'min':-0.005,'max':0.005,'palette':TREND_PALETTE},'Annual NDVI trend')
        folium.LayerControl(collapsed=False).add_to(m)
        st_folium(m,height=560,use_container_width=True)
    with right:
        st.subheader('Vegetation screening indicators')
        st.write(f'**Area below NDVI 0.20:** {low_area:,.0f} km²')
        st.write(f'**Area below anomaly -0.10:** {negative_area:,.0f} km²')
        st.write(f'**Baseline:** {BASELINE_START}–{BASELINE_END} {season} median')
        st.info('These indicators screen vegetation conditions; they do not directly measure drought, crop failure, production or food insecurity.')
        selected = pd.DataFrame([{'year':year,'season':season,'mean_ndvi':mean_ndvi,'mean_ndvi_anomaly':mean_anomaly,'low_ndvi_area_km2':low_area,'negative_anomaly_area_km2':negative_area,'observations':obs}])
        st.download_button('Download selected indicators (CSV)',selected.to_csv(index=False),f'somalia_{year}_{season}_indicators.csv','text/csv')
with seasonal_tab:
    st.subheader(f'National {season} NDVI time series')
    df = seasonal_series(season)
    fig = px.line(df,x='Year',y='Mean NDVI',markers=True,title=f'{season} mean NDVI across Somalia ({START_YEAR}–{END_YEAR})')
    fig.update_layout(height=430,yaxis_title='Mean NDVI')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button('Download seasonal time series (CSV)',df.to_csv(index=False),f'somalia_{season.lower()}_ndvi_timeseries.csv','text/csv')
with trend_tab:
    st.subheader('Pixel-level annual vegetation trend')
    ys = ee.List.sequence(START_YEAR,END_YEAR)
    def pair(y):
        annual = modis.filter(ee.Filter.calendarRange(y,y,'year')).median().rename('NDVI').toFloat()
        return ee.Image.constant(y).rename('year').toFloat().addBands(annual)
    coll = ee.ImageCollection.fromImages(ys.map(pair))
    fit = coll.select(['year','NDVI']).reduce(ee.Reducer.linearFit())
    slope = fit.select('scale').rename('annual_NDVI_trend').updateMask(coll.select('NDVI').count().gte(15)).clip(somalia)
    with st.spinner('Calculating trend statistics…'):
        mean_slope = region_mean(slope,somalia,'annual_NDVI_trend')
        pos_ha = area_km2(slope.gt(0),somalia)*100
        neg_ha = area_km2(slope.lt(0),somalia)*100
    a,b,c = st.columns(3)
    a.metric('Mean annual NDVI trend','N/A' if mean_slope is None else f'{mean_slope:+.6f}')
    b.metric('Positive trend area',f'{pos_ha:,.0f} ha')
    c.metric('Negative trend area',f'{neg_ha:,.0f} ha')
    tm = folium.Map(location=[5.2,46.2],zoom_start=6,tiles='OpenStreetMap',control_scale=True)
    trend_boundary = folium.GeoJson(somalia_fc.getInfo(),name='Somalia boundary',style_function=lambda f:{'color':'#26352a','weight':1.8,'fillOpacity':0}).add_to(tm)
    tm.fit_bounds(trend_boundary.get_bounds(), padding=(24,24), max_zoom=7)
    add_ee_layer(tm,slope,{'min':-0.005,'max':0.005,'palette':TREND_PALETTE},'Annual NDVI trend')
    add_map_legend(tm,'Annual NDVI trend',TREND_PALETTE,'Declining','Increasing','Slope: -0.005 to +0.005 NDVI/year')
    folium.LayerControl().add_to(tm)
    st_folium(tm,height=520,use_container_width=True)
    st.caption('Slope is annual NDVI change per year. Trends are descriptive, not significance tests; positive and negative area estimates may not sum to total national area.')
    out = pd.DataFrame([{'period':'2001–2025','mean_annual_ndvi_trend':mean_slope,'positive_trend_area_ha':pos_ha,'negative_trend_area_ha':neg_ha,'minimum_valid_annual_observations':15}])
    st.download_button('Download trend statistics (CSV)',out.to_csv(index=False),'somalia_vegetation_trend_statistics.csv','text/csv')
with method_tab:
    st.subheader('Data and methodology')
    st.markdown('**Satellite product:** MODIS Terra Vegetation Indices MOD13Q1 Collection 6.1 (`MODIS/061/MOD13Q1`).\n\n**Boundary:** USDOS LSIB Simple 2017 (`USDOS/LSIB_SIMPLE/2017`), filtered to Somalia.\n\n**Period:** 2001–2025; seasonal baseline 2001–2020.\n\n**NDVI:** scaled by 0.0001; `DetailedQA` bits 0–1 are filtered to good quality.\n\n**Seasons:** Gu (Apr–Jun), Deyr (Oct–Dec), Jilaal (Jan–Mar), Hagaa (Jul–Sep). These are calendar-based approximations.\n\n**Anomaly:** selected-year seasonal median minus same-season 2001–2020 median.\n\n**Trend:** pixel-wise linear regression of annual median NDVI against year; minimum 15 valid annual observations.\n\n**Area estimates:** pixel area reduced at 5 km scale; approximate and sensitive to masking and projection.')
    st.warning('NDVI is a vegetation greenness/activity indicator, not direct evidence of drought, crop failure, land degradation or food insecurity. Trend estimates are descriptive and have not been tested for statistical significance.')
st.divider()
st.caption(f'Somalia Vegetation Intelligence · Google Earth Engine Data Catalog · {datetime.utcnow():%Y-%m-%d %H:%M UTC}')
