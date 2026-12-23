"""مراقب الخضراء: يسحب Sentinel-2 ويحسب حالة كل حديقة ويكتب site/data.enc مشفّراً.
الأسرار الثلاثة (EE_KEY, PARKS_DATA, APP_PASSWORD) تُقرأ من GitHub Secrets ولا تُطبع."""
import base64, gzip, json, math, os, sys, time, urllib.request
import numpy as np, pandas as pd, ee
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

HISTORY_START = '2021-01-04'
MAX_CLOUD, CS_MIN, MIN_VALID = 80, 0.60, 0.60
BAD_SCL = [3, 8, 9, 10, 11]
BASE_YEARS, WINDOW_DAYS, RECENT_DAYS = 5, 21, 42
DROP_NDVI, DROP_NDRE, Z_MIN = 0.05, 0.03, 1.5
GREEN_NDVI, MIN_NDRE_AREA = 0.20, 3000
SALT, ROUNDS = b'kirkuk-green-monitor:v1', 600_000
COLS = ['park_id', 'week', 'n_img', 'NDVI', 'NDRE', 'valid', 'green', 'NDVI_pl']
PLANT_NDVI, HEALTH_REF_Q, HEALTH_MIN_PARKS = 0.30, 0.75, 20
ORDER = {'declining': 0, 'converted': 1, 'watch': 2, 'no_data': 3, 'stable': 4}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site', 'data.enc')


def secret(name):
    v = os.environ.get(name, '').strip()
    if not v:
        sys.exit(f'ERROR: secret {name} is missing. Add it in Settings > Secrets and variables > Actions.')
    return v


def read_places(text):
    """النص القديم JSON، والجديد KGM2: ملف gzip بترميز base64، وبعده رابط التعديلات إن وُجد"""
    url = ''
    if 'https://script.google.com/' in text:
        text, url = text.split('https://script.google.com/', 1)
        url = 'https://script.google.com/' + url.split()[0]
    if text.startswith('KGM2:'):
        text = gzip.decompress(base64.b64decode(''.join(text[5:].split()), validate=True)).decode()
    d = json.loads(text)
    return d['parks'], d.get('sites', []), url


def load_edits(url):
    for wait in (5, 20, 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
            if d.get('ok'):
                return {int(e['id']): e for e in d['edits']}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        time.sleep(wait)
    return None


def regroup(parks, sites, edits):
    """المراقبة للمواقع المنفّذة حسب آخر تعديل. الصنف الأصلي (kind) يبقى كما في الرسالة."""
    mon, rest, since = [], [], {}
    for p in parks + sites:
        e, k0 = edits.get(p['park_id']), p.get('kind', 'impl')
        k = e['kind'] if e else k0
        (mon if k.startswith('impl') else rest).append(p)
        if k.startswith('impl') and not k0.startswith('impl'):
            since[p['park_id']] = str(e['at'])[:10]
    return mon, rest, since


def to_ee(parks):
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Polygon(p['ring'], None, False),
                                            {'park_id': p['park_id']}) for p in parks])


def prep(img):
    clear = img.select('SCL').remap(BAD_SCL, [0] * len(BAD_SCL), 1)
    cs = img.select('cs_cdf').unmask(1, False).gte(CS_MIN)
    ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndre = img.normalizedDifference(['B8A', 'B5']).rename('NDRE')
    return (ndvi.addBands(ndre).toFloat().updateMask(clear).updateMask(cs)
            .copyProperties(img, ['system:time_start']))


def s2col(bbox):
    csp = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
    return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(ee.Geometry.BBox(*bbox))
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_CLOUD)).linkCollection(csp, ['cs_cdf']))


def planted_mask(bbox, last_year):
    """المزروع: بكسل وصل وسيط NDVI ربيعه (آذار-أيار) 0.30 في سنة واحدة على الأقل منذ 2021"""
    s2, start = s2col(bbox), int(HISTORY_START[:4])
    sp = [s2.filterDate(f'{y}-03-01', f'{y}-06-01').map(prep).select('NDVI').median() for y in range(start, last_year + 1)]
    return ee.ImageCollection(sp).max().gte(PLANT_NDVI).unmask(0).rename('planted')


def planted_area(fc, planted):
    a = ee.Image.pixelArea()
    img = a.multiply(planted).rename('planted_m2').addBands(a.rename('poly_m2'))
    r = img.reduceRegions(collection=fc, reducer=ee.Reducer.sum(), scale=10, crs='EPSG:32638', tileScale=2).getInfo()
    return {f['properties']['park_id']: f['properties'].get('planted_m2') for f in r['features']}


def weekly_fc(weeks, fc, bbox, planted=None):
    s2 = s2col(bbox)
    empty = ee.ImageCollection([ee.Image.constant([0, 0]).rename(['NDVI', 'NDRE']).toFloat().updateMask(0)])

    def one(w):
        d = ee.Date(w)
        col = s2.filterDate(d, d.advance(7, 'day'))
        m = ee.ImageCollection(col.map(prep)).merge(empty).median()
        ndvi = m.select('NDVI')
        img = (m.addBands(ndvi.mask().unmask(0).rename('valid'))
                .addBands(ndvi.gte(GREEN_NDVI).rename('green'))
                .addBands(ndvi.updateMask(planted).rename('NDVI_pl')))
        r = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, crs='EPSG:32638', tileScale=2)
        n = col.size()
        return r.map(lambda f: f.set({'week': d.format('YYYY-MM-dd'), 'n_img': n}))
    return ee.FeatureCollection(ee.List(weeks).map(one)).flatten().select(COLS, None, False)


def fetch(weeks, fc, bbox, planted, tries=5):
    for k in range(tries):
        try:
            feats = weekly_fc(weeks, fc, bbox, planted).getInfo()['features']
            return pd.DataFrame([f['properties'] for f in feats]).reindex(columns=COLS)
        except ee.EEException as e:
            msg = str(e).lower()
            if any(t in msg for t in ('timed out', 'memory', 'too large', 'payload')) and len(weeks) > 1:
                h = len(weeks) // 2
                return pd.concat([fetch(weeks[:h], fc, bbox, planted), fetch(weeks[h:], fc, bbox, planted)])
            if k == tries - 1 or not any(t in msg for t in ('too many', 'internal', 'timed out', 'unavailable', 'quota')):
                raise
            time.sleep(10 * 2 ** k)


def anomalies(ts):
    d = ts[(ts.valid >= MIN_VALID) & ts.NDVI.notna()].copy()
    d['date'] = pd.to_datetime(d.week)
    out = []
    for _, g in d.groupby('park_id'):
        g = g.sort_values('date').copy()
        day = (g.date - pd.Timestamp('2000-01-01')).dt.days.to_numpy(float)
        lag = day[:, None] - day[None, :]
        yr = np.round(lag / 365.25)
        ref = (yr >= 1) & (yr <= BASE_YEARS) & (np.abs(lag - yr * 365.25) <= WINDOW_DAYS)
        for b in ('NDVI', 'NDRE'):
            v = g[b].to_numpy(float)
            base, sd = np.full(len(g), np.nan), np.full(len(g), np.nan)
            for i in range(len(g)):
                m = ref[i] & np.isfinite(v)
                if m.sum() >= 6 and len(np.unique(yr[i][m])) >= 3:
                    base[i] = np.median(v[m])
                    sd[i] = max(1.4826 * np.median(np.abs(v[m] - base[i])), 0.02)
            g[f'{b}_base'], g[f'{b}_sd'], g[f'{b}_anom'] = base, sd, v - base
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    for b, drop in (('NDVI', DROP_NDVI), ('NDRE', DROP_NDRE)):
        grp = d.groupby('week')[f'{b}_anom']
        city = grp.transform('median').where(grp.transform('count') >= 20, 0.0)
        d[f'{b}_adj'] = d[f'{b}_anom'] - city
        d[f'{b}_dec'] = ((d[f'{b}_adj'] <= -drop) & (d[f'{b}_adj'] <= -Z_MIN * d[f'{b}_sd'])
                         & (d[f'{b}_anom'] <= -drop / 2))
    return d


def classify(d, parks, asof):
    asof = pd.Timestamp(asof)
    rec = d[(d.date <= asof) & (d.date > asof - pd.Timedelta(days=RECENT_DAYS)) & d.NDVI_base.notna()]
    rec = rec.sort_values('date').groupby('park_id').tail(3)
    rows = []
    for p in parks:
        r = rec[rec.park_id == p['park_id']]
        row = {'park_id': p['park_id'], 'name': p.get('name', ''), 'area_m2': p['area_m2'], 'note': p.get('note', ''), 'kind': p.get('kind', 'impl'),
               **{k: p[k] for k in ('near', 'text', 'facts', 'need', 'planted_m2') if k in p},
               'lat': p['lat'], 'lon': p['lon'], 'weeks_used': len(r), 'status': 'no_data'}
        if len(r) >= 2:
            use_re = p['area_m2'] >= MIN_NDRE_AREA and r.NDRE_base.notna().all()
            nv, nr = int(r.NDVI_dec.sum()), int(r.NDRE_dec.sum()) if use_re else 0
            m = r[['NDVI', 'NDVI_base', 'NDVI_adj', 'NDRE', 'NDRE_base', 'green']].mean()
            if nv >= 2 and (nr >= 2 or not use_re):
                s = 'declining'
            elif (nv >= 2 or nr >= 2 or (r.NDVI_dec.iloc[-1] and (not use_re or r.NDRE_dec.iloc[-1]))) and m.NDVI < m.NDVI_base:
                s = 'watch'
            else:
                s = 'stable'
            row.update(status=s, last_week=r.week.iloc[-1], ndvi=m.NDVI, ndvi_base=m.NDVI_base,
                       ndvi_change_adj=m.NDVI_adj, ndre=m.NDRE, ndre_base=m.NDRE_base, ndre_used=bool(use_re),
                       green_share=m.green, low_cover=bool(m.NDVI < GREEN_NDVI))
        if p.get('pending'):
            row['status'] = 'converted'
        rows.append(row)
    return rows


def clean(x):
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round(float(x), 4) if math.isfinite(x) else None
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    return x


def health(d, asof):
    """مؤشر الصحة: NDVI داخل المزروع ÷ المئين 75 للحدائق بنفس الأسبوع ×100. القيمة الحالية = وسيط آخر 4 أسابيع صالحة"""
    if 'NDVI_pl' not in d or d.NDVI_pl.notna().sum() == 0:
        return {}
    x = d[d.NDVI_pl.notna() & (d.date <= pd.Timestamp(asof))].copy()
    g = x.groupby('week').NDVI_pl
    x['ref'], x['n'] = g.transform(lambda v: v.quantile(HEALTH_REF_Q)), g.transform('count')
    x = x[x.n >= HEALTH_MIN_PARKS]
    x['HI'] = (x.NDVI_pl / x.ref * 100).clip(upper=150)
    out = {}
    for k, gg in x.sort_values('date').groupby('park_id'):
        last = gg.tail(4)
        if len(last) and last.date.iloc[-1] > pd.Timestamp(asof) - pd.Timedelta(days=RECENT_DAYS * 2):
            h = float(last.HI.median())
            out[k] = {'health': h, 'health_cls': 'good' if h >= 80 else 'mid' if h >= 60 else 'weak', 'ndvi_pl': float(last.NDVI_pl.median())}
        sp = gg[gg.date.dt.month.between(3, 5)]
        out.setdefault(k, {})['health_years'] = [[int(y), float(v.HI.median())] for y, v in sp.groupby(sp.date.dt.year) if len(v) >= 3]
    return out


def years(d):
    """لكل حديقة ولكل سنة: وسيط NDVI الربيع (آذار-أيار)، وقمته (المئين 90)، ونسبة الخضرة في الربيع، ووسيط الصيف (تموز-آب)"""
    m, y, out = d.date.dt.month, d.date.dt.year, {}
    for (k, yr), g in d.assign(y=y, m=m).groupby(['park_id', 'y']):
        sp, su = g[g.m.between(3, 5)], g[g.m.between(7, 8)]
        if len(sp) < 3 and len(su) < 3:
            continue
        ok = len(sp) >= 3
        out.setdefault(k, []).append([int(yr), sp.NDVI.median() if ok else None, sp.NDVI.quantile(.9) if ok else None,
                                      sp.green.median() if ok else None, su.NDVI.median() if len(su) >= 3 else None])
    return out


def build(ts, parks, weeks, sites=()):
    d, asof = anomalies(ts), weeks[-1]
    rows = classify(d, parks, asof)
    before = {r['park_id']: r['status'] for r in classify(d, parks, weeks[-2])}
    yr = d[d.date > pd.Timestamp(asof) - pd.Timedelta(days=364)]
    ser = {k: [[r.week, r.NDVI, r.NDVI_base, r.NDRE, r.NDRE_base] for r in g.sort_values('date').itertuples()]
           for k, g in yr.groupby('park_id')}
    ring = {p['park_id']: p['ring'] for p in parks}
    yrs, hl = years(d), health(d, asof)
    for r in rows:
        r['years'] = yrs.get(r['park_id'], [])
        r.update(hl.get(r['park_id'], {}))
        r['new'] = r['status'] == 'declining' and before[r['park_id']] != 'declining'
        r['series'], r['ring'] = ser.get(r['park_id'], []), [[round(x, 6), round(y, 6)] for x, y in ring[r['park_id']]]
    rows.sort(key=lambda r: (ORDER[r['status']], r.get('ndvi_change_adj', 0)))
    out = clean(rows)
    for r, src in zip(out, rows):
        r['ring'], r['lat'], r['lon'] = src['ring'], src['lat'], src['lon']
    return {'schema': 2, 'week': asof, 'generated_at': pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'), 'parks': out, 'sites': list(sites)}


def encrypt(obj, password):
    key = PBKDF2HMAC(SHA256(), 32, SALT, ROUNDS).derive(password.encode())
    nonce = os.urandom(12)
    raw = gzip.compress(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode())
    return nonce + AESGCM(key).encrypt(nonce, raw, None)


def all_weeks(today=None):
    """أسابيع كاملة فقط (اثنين-أحد) مع يومين انتظار لوصول الصور"""
    t = pd.Timestamp(today) if today else pd.Timestamp.now('UTC').tz_localize(None).normalize()
    return [d.strftime('%Y-%m-%d') for d in pd.date_range(HISTORY_START, t - pd.Timedelta(days=9), freq='7D')]


def main():
    key, password = secret('EE_KEY'), secret('APP_PASSWORD')
    if len(password) < 12:
        sys.exit('ERROR: APP_PASSWORD must be at least 12 characters.')
    try:
        parks, sites, url = read_places(secret('PARKS_DATA'))
    except (ValueError, KeyError, TypeError, OSError, EOFError):
        sys.exit('ERROR: PARKS_DATA is incomplete. Copy the whole text of the PARKS_DATA file again.')
    try:
        info = json.loads(key)
        cred = ee.ServiceAccountCredentials(info['client_email'], key_data=key)
    except (ValueError, KeyError, TypeError):
        sys.exit('ERROR: EE_KEY is incomplete. Copy the whole text of the JSON key file again.')
    edits = load_edits(url) if url else {}
    if url:
        print('Edits: OK' if edits is not None else 'Edits: not reachable, thesis status used', flush=True)
    parks, sites, since = regroup(parks, sites, edits or {})
    ee.Initialize(cred, project=info['project_id'])
    pts = [c for p in parks for c in p['ring']]
    bbox = [min(x for x, _ in pts), min(y for _, y in pts), max(x for x, _ in pts), max(y for _, y in pts)]
    weeks, fc, parts = all_weeks(), to_ee(parks), []
    planted = planted_mask(bbox, int(weeks[-1][:4]))
    try:
        pa = planted_area(fc, planted)
    except ee.EEException:
        pa = {}
    for p in parks:
        if pa.get(p['park_id']) is not None:
            p['planted_m2'] = pa[p['park_id']]
    print(f'Parks: {len(parks)} | Weeks: {len(weeks)} | Last week starts: {weeks[-1]}', flush=True)
    for i in range(0, len(weeks), 12):
        parts.append(fetch(weeks[i:i + 12], fc, bbox, planted))
        print(f'{min(i + 12, len(weeks))}/{len(weeks)}', flush=True)
    ts = pd.concat(parts, ignore_index=True)
    if len(ts) != len(weeks) * len(parks):
        sys.exit(f'ERROR: expected {len(weeks) * len(parks)} rows, got {len(ts)}. Old data was kept.')
    for i, day in since.items():   # قراءات ما قبل التنفيذ لا تدخل في «المعتاد»
        ts.loc[(ts.park_id == i) & (ts.week < day), ['NDVI', 'NDRE']] = np.nan
    res = build(ts, parks, weeks, sites)
    res['edit_url'] = url
    with open(OUT, 'wb') as f:
        f.write(encrypt(res, password))
    print('RESULT: OK')   # سجل التشغيل عام، لذلك لا تُطبع أي نتيجة عن الحدائق


if __name__ == '__main__':
    main()
