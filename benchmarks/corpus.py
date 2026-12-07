"""The benchmark corpus, in one place.

Every study draws its series from a named ARM defined here, so "which data was
this run on" always has a one-word answer. Arms are enumerated by fixed,
reproducible rules (FRED popularity ranking, or a public competition file) —
never hand-picked tickers. All arms forecast the one-step *change*
(fred._to_changes: first difference, log-difference for strictly-positive
levels).

  daily      FRED daily universe by popularity (fred_universe.enumerate_daily).
             Business-day observations: the week is m=5, the month m=21.
  weekly     FRED `weekly` tag by popularity, non-price, full history. m=52.
  monthly    FRED `monthly` tag by popularity, non-price, full history. m=12 —
             the annual cycle (NSA series carry real seasonality in changes).
  m4-hourly  The M4 competition hourly set (414 series, public CSV): the
             strongly-seasonal home turf of seasonal methods. m=24.

Frequency is verified per series from the cached dates (median day gap), not
trusted from the tag. Use iter_arm(name) -> yields (sid, title, changes).
"""
from __future__ import annotations
import collections
import csv
import io
import json
import os
import statistics
import urllib.request
from datetime import date

import fred

ARMS = {
    "daily":     dict(m=5,  gap=(0, 4),    min_changes=500, test=300),
    "weekly":    dict(m=52, gap=(5, 10),   min_changes=300, test=200),
    "monthly":   dict(m=12, gap=(25, 45),  min_changes=300, test=200),
    "m4-hourly": dict(m=24, gap=None,      min_changes=500, test=300),
    # Nulls with zero true forecastability (issue #250 review). Each copies the
    # length and title of a daily econ series, so any skill measured on them is
    # the baseline-estimation overhead at real lengths. perm-daily keeps each
    # series' marginal law and destroys its temporal order.
    "null-gauss":   dict(m=5, gap=None, min_changes=500, test=300),
    "null-t4":      dict(m=5, gap=None, min_changes=500, test=300),
    "null-laplace": dict(m=5, gap=None, min_changes=500, test=300),
    "perm-daily":   dict(m=5, gap=None, min_changes=500, test=300),
    # US Treasury Daily Treasury Statement (Fiscal Data API, public domain): each
    # deposit and withdrawal line of the Treasury General Account, each public-debt
    # cash issue and redemption line, and the account's closing balance. Business
    # days. Lines are taken from DTS_START (the October 2021 redesign gave today's
    # line names); a line absent on a statement date is a zero flow that day.
    "daily-fiscal": dict(m=5, gap=None, min_changes=500, test=300),
    # A mixed hourly panel unlike M4 or GIFT-Eval, all from public sources on a window
    # after every model's training cutoff (HOURLY_START..HOURLY_END, UTC hours):
    # NYISO day-ahead and real-time zonal prices, a spread sample of generator-node
    # prices, zonal load and fuel mix; AEMO regional price and demand (Australia);
    # Elexon system price, demand and generation by fuel (Great Britain); USGS
    # streamflow; ASOS airport temperature, wind and pressure (Iowa Environmental
    # Mesonet). Sub-hourly data is averaged to the hour; a series is kept when it
    # covers 95% of the hours, and short gaps carry the last value forward.
    "hourly-mix": dict(m=24, gap=None, min_changes=1000, test=300),
}
HOURLY_START = os.environ.get("HOURLY_START", "2026-09-25")
HOURLY_END = os.environ.get("HOURLY_END", "2026-12-06")
DTS_START = os.environ.get("DTS_START", "2021-10-01")
_DTS_API = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/"
NULL_N = int(os.environ.get("NULL_N", 500))       # daily econ series each null copies

_M4_URL = ("https://raw.githubusercontent.com/Mcompetitions/M4-methods/"
           "master/Dataset/Train/Hourly-train.csv")
_M4_CACHE = os.path.join(fred._CACHE, "m4_hourly.csv")


def freq_gap(levels, k=13):
    """Median day-gap of the first k observations (frequency check)."""
    ds = [date.fromisoformat(d) for d, _ in levels[:k]]
    if len(ds) < 3:
        return None
    return statistics.median((b - a).days for a, b in zip(ds[:-1], ds[1:]))


def _iter_fred(arm, limit):
    lo, hi = ARMS[arm]["gap"]
    min_ch = ARMS[arm]["min_changes"]
    if arm == "daily":
        import fred_universe
        metas = fred_universe.enumerate_daily(limit)
    else:
        # tag-enumerated, non-price, FULL history (fetch_freq.py fetches these)
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "comparisons"))
        import fetch_freq
        import fred_universe as fu
        metas = [s for s in fetch_freq.enumerate_tag(arm, limit)
                 if fu.asset_class(s.get("title", "")) not in fetch_freq.PRICE]
    n = 0
    for meta in metas:
        sid = meta["id"]
        path = os.path.join(fred._CACHE, f"{sid}.csv")
        levels = (fred._load_levels(sid) if os.path.exists(path) or arm == "daily"
                  else fred._fetch(sid, start="1900-01-01"))
        if levels and not os.path.exists(path) and len(levels) > 20:
            with open(path, "w") as f:
                for d, v in levels:
                    f.write(f"{d},{v}\n")
        if not levels:
            continue
        g = freq_gap(levels)
        if g is None or not (lo <= g <= hi):
            continue
        ch = fred._to_changes(levels)
        if len(ch) >= min_ch:
            n += 1
            yield sid, meta.get("title", ""), ch


def _dts_table(table, fields):
    """Every row of one DTS table from DTS_START, cached as JSON under the FRED cache."""
    import time
    path = os.path.join(fred._CACHE, "dts", f"{table}_{DTS_START}.json")
    if os.path.exists(path):
        return json.load(open(path))
    rows, page = [], 1
    while True:
        url = (f"{_DTS_API}{table}?filter=record_date:gte:{DTS_START}&sort=record_date"
               f"&fields={','.join(fields)}&page%5Bsize%5D=10000&page%5Bnumber%5D={page}")
        with urllib.request.urlopen(url, timeout=120) as r:
            js = json.load(r)
        rows += js["data"]
        if page >= js["meta"]["total-pages"]:
            break
        page += 1
        time.sleep(0.3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(rows, open(path, "w"))
    return rows


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _iter_dts():
    """Daily Treasury Statement lines as (sid, title, changes). Flow lines fill a
    statement date with no row as zero; the closing balance is a level."""
    import re
    min_ch = ARMS["daily-fiscal"]["min_changes"]
    flows = collections.defaultdict(dict)
    dates = set()
    for r in _dts_table("deposits_withdrawals_operating_cash",
                        ["record_date", "transaction_type", "transaction_catg", "transaction_today_amt"]):
        dates.add(r["record_date"])
        catg = r["transaction_catg"] if r["transaction_catg"] not in (None, "null", "") else "Total"
        v = _num(r["transaction_today_amt"])
        if v is not None:
            key = ("TGA " + r["transaction_type"], catg)
            flows[key][r["record_date"]] = flows[key].get(r["record_date"], 0.0) + v
    for r in _dts_table("public_debt_transactions",
                        ["record_date", "transaction_type", "security_market", "security_type",
                         "security_type_desc", "transaction_today_amt"]):
        dates.add(r["record_date"])
        desc = " ".join(x for x in (r.get("security_market"), r.get("security_type"), r.get("security_type_desc"))
                        if x not in (None, "null", ""))
        v = _num(r["transaction_today_amt"])
        if v is not None:
            key = ("Public debt " + r["transaction_type"], desc)
            flows[key][r["record_date"]] = flows[key].get(r["record_date"], 0.0) + v
    days = sorted(dates)
    for (kind, catg), by in sorted(flows.items()):
        levels = [(d, by.get(d, 0.0)) for d in days if d >= min(by)]
        ch = fred._to_changes(levels)
        if len(ch) >= min_ch:
            sid = "DTS_" + re.sub(r"[^A-Za-z0-9]+", "_", f"{kind}_{catg}").strip("_")
            yield sid, f"Daily Treasury Statement, {kind}: {catg} ($M)", ch
    bal = {}
    for r in _dts_table("operating_cash_balance", ["record_date", "account_type", "open_today_bal"]):
        if "Closing Balance" in (r.get("account_type") or ""):
            v = _num(r["open_today_bal"])
            if v is not None:
                bal[r["record_date"]] = v
    ch = fred._to_changes(sorted(bal.items()))
    if len(ch) >= min_ch:
        yield "DTS_TGA_Closing_Balance", "Daily Treasury Statement, Treasury General Account closing balance ($M)", ch


# ---- hourly-mix ---------------------------------------------------------------
def _get(url, binary=False, tries=3):
    import time
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skaters-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                b = r.read()
            return b if binary else b.decode("utf-8", "replace")
        except Exception:                                 # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def _hour(dt):
    """UTC hour key 'YYYY-MM-DDTHH' of an aware datetime."""
    from datetime import timezone
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H")


def _hours():
    from datetime import datetime, timedelta, timezone
    t = datetime.fromisoformat(HOURLY_START).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(HOURLY_END).replace(tzinfo=timezone.utc)
    out = []
    while t < end:
        out.append(t.strftime("%Y-%m-%dT%H"))
        t += timedelta(hours=1)
    return out


def _months():
    from datetime import date as _d
    y, m = int(HOURLY_START[:4]), int(HOURLY_START[5:7])
    ey, em = int(HOURLY_END[:4]), int(HOURLY_END[5:7])
    out = []
    while (y, m) <= (ey, em):
        out.append(_d(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


class _Acc:
    """Accumulate (sid, hour) -> mean of the sub-hourly values in that hour."""
    def __init__(self):
        self.s = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
        self.title = {}

    def add(self, sid, title, hour, v):
        if v is None:
            return
        c = self.s[sid][hour]
        c[0] += v
        c[1] += 1
        self.title.setdefault(sid, title)

    def dump(self):
        return {sid: {"title": self.title[sid], "v": {h: c[0] / c[1] for h, c in by.items()}}
                for sid, by in self.s.items()}


def _nyiso(acc, n_gen=int(os.environ.get("HOURLY_NYISO_GEN", 120))):
    """NYISO public monthly archives: local time with an EST/EDT column."""
    import io as _io
    import zipfile
    from datetime import datetime, timedelta, timezone
    off = {"EST": -5, "EDT": -4}

    def stamp(ts, tz):
        d = datetime.strptime(ts, "%m/%d/%Y %H:%M:%S" if ts.count(":") == 2 else "%m/%d/%Y %H:%M")
        return d.replace(tzinfo=timezone(timedelta(hours=off.get(tz, -5))))

    gens = None
    for m in _months():
        # zonal prices carry no zone column: Eastern prevailing time, hour-beginning
        # (day-ahead) or 5-minute (real-time, averaged to the hour)
        for kind, label in (("damlbmp_zone", "day-ahead"), ("rtlbmp_zone", "real-time")):
            raw = _get(f"https://mis.nyiso.com/public/csv/{kind.split('_')[0]}/{m:%Y%m}01{kind}_csv.zip", binary=True)
            zf = zipfile.ZipFile(_io.BytesIO(raw))
            for name in sorted(zf.namelist()):
                day = datetime.strptime(name[:8], "%Y%m%d")
                for r in csv.DictReader(_io.TextIOWrapper(zf.open(name), encoding="utf-8")):
                    d = datetime.strptime(r["Time Stamp"], "%m/%d/%Y %H:%M") if r["Time Stamp"].count(":") == 1 \
                        else datetime.strptime(r["Time Stamp"], "%m/%d/%Y %H:%M:%S")
                    # Eastern time: EDT before the first Sunday of November, EST after
                    edt = day < _fall_back(day.year)
                    h = _hour(d.replace(tzinfo=timezone(timedelta(hours=-4 if edt else -5))))
                    acc.add(f"NYISO_{label}_{r['Name']}", f"NYISO {label} zonal price {r['Name']} ($/MWh)",
                            h, _num(r["LBMP ($/MWHr)"]))
        raw = _get(f"https://mis.nyiso.com/public/csv/damlbmp/{m:%Y%m}01damlbmp_gen_csv.zip", binary=True)
        zf = zipfile.ZipFile(_io.BytesIO(raw))
        names = sorted(zf.namelist())
        for name in names:
            day = datetime.strptime(name[:8], "%Y%m%d")
            rdr = list(csv.DictReader(_io.TextIOWrapper(zf.open(name), encoding="utf-8")))
            if gens is None:                               # a fixed, evenly spread sample of nodes
                ids = sorted({r["PTID"] for r in rdr}, key=int)
                gens = set(ids[::max(1, len(ids) // n_gen)][:n_gen])
            edt = day < _fall_back(day.year)
            for r in rdr:
                if r["PTID"] in gens:
                    d = datetime.strptime(r["Time Stamp"], "%m/%d/%Y %H:%M")
                    acc.add(f"NYISO_gen_{r['PTID']}", f"NYISO day-ahead generator price {r['Name']} ($/MWh)",
                            _hour(d.replace(tzinfo=timezone(timedelta(hours=-4 if edt else -5)))), _num(r["LBMP ($/MWHr)"]))
        for kind, col, key, label in (("pal", "Load", "Name", "load (MW)"),
                                      ("rtfuelmix", "Gen MW", "Fuel Category", "generation (MW)")):
            raw = _get(f"https://mis.nyiso.com/public/csv/{kind}/{m:%Y%m}01{kind}_csv.zip", binary=True)
            zf = zipfile.ZipFile(_io.BytesIO(raw))
            for name in sorted(zf.namelist()):
                for r in csv.DictReader(_io.TextIOWrapper(zf.open(name), encoding="utf-8")):
                    tz = r.get("Time Zone", "EST")
                    acc.add(f"NYISO_{kind}_{r[key]}", f"NYISO {r[key]} {label}",
                            _hour(stamp(r["Time Stamp"], tz)), _num(r[col]))


def _fall_back(year):
    """US fall-back date: first Sunday of November."""
    from datetime import datetime, timedelta
    d = datetime(year, 11, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7)


def _aemo(acc):
    """AEMO price and demand, 5-minute, market time (UTC+10, no daylight saving), period ending."""
    from datetime import datetime, timedelta, timezone
    for region in ("NSW1", "QLD1", "VIC1", "SA1", "TAS1"):
        for m in _months():
            txt = _get(f"https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{m:%Y%m}_{region}.csv")
            for r in csv.DictReader(io.StringIO(txt)):
                d = datetime.strptime(r["SETTLEMENTDATE"], "%Y/%m/%d %H:%M:%S").replace(
                    tzinfo=timezone(timedelta(hours=10))) - timedelta(minutes=5)
                h = _hour(d)
                acc.add(f"AEMO_price_{region}", f"AEMO {region} regional reference price (A$/MWh)", h, _num(r["RRP"]))
                acc.add(f"AEMO_demand_{region}", f"AEMO {region} total demand (MW)", h, _num(r["TOTALDEMAND"]))


def _elexon(acc):
    """Elexon BMRS (Great Britain): half-hourly, UTC start times."""
    from datetime import date as _d, datetime, timedelta
    a, b = _d.fromisoformat(HOURLY_START), _d.fromisoformat(HOURLY_END)
    base = "https://data.elexon.co.uk/bmrs/api/v1/"
    d = a
    while d < b:
        e = min(d + timedelta(days=6), b - timedelta(days=1))
        for r in json.loads(_get(f"{base}datasets/FUELHH?settlementDateFrom={d}&settlementDateTo={e}&format=json"))["data"]:
            h = _hour(datetime.fromisoformat(r["startTime"].replace("Z", "+00:00")))
            acc.add(f"UK_gen_{r['fuelType']}", f"Great Britain generation, {r['fuelType']} (MW)", h, _num(r["generation"]))
        for r in json.loads(_get(f"{base}demand/outturn?settlementDateFrom={d}&settlementDateTo={e}&format=json"))["data"]:
            h = _hour(datetime.fromisoformat(r["startTime"].replace("Z", "+00:00")))
            acc.add("UK_demand", "Great Britain initial demand outturn (MW)", h, _num(r["initialDemandOutturn"]))
        d = e + timedelta(days=1)
    d = a
    while d < b:
        for r in json.loads(_get(f"{base}balancing/settlement/system-prices/{d}?format=json"))["data"]:
            h = _hour(datetime.fromisoformat(r["startTime"].replace("Z", "+00:00")))
            acc.add("UK_system_price", "Great Britain system sell price (GBP/MWh)", h, _num(r["systemSellPrice"]))
        d += timedelta(days=1)


_US_STATES = ("AL AZ AR CA CO CT FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC "
              "ND OH OK OR PA SC SD TN TX UT VT VA WA WV WI WY").split()


def _usgs(acc, per_state=int(os.environ.get("HOURLY_USGS_PER_STATE", 6))):
    """USGS NWIS instantaneous streamflow (00060), a spread sample of active gauges per state."""
    from datetime import datetime
    for st in _US_STATES:
        txt = _get(f"https://waterservices.usgs.gov/nwis/site/?format=rdb&stateCd={st}&parameterCd=00060"
                   f"&siteStatus=active&hasDataTypeCd=iv&siteType=ST")
        sites = [ln.split("\t")[1] for ln in txt.splitlines()
                 if ln.startswith("USGS\t")]
        if not sites:
            continue
        pick = sites[::max(1, len(sites) // per_state)][:per_state]
        js = json.loads(_get(f"https://waterservices.usgs.gov/nwis/iv/?format=json&sites={','.join(pick)}"
                             f"&parameterCd=00060&startDT={HOURLY_START}&endDT={HOURLY_END}"))
        for ts in js["value"]["timeSeries"]:
            site = ts["sourceInfo"]["siteCode"][0]["value"]
            name = ts["sourceInfo"]["siteName"]
            for blk in ts["values"]:
                for p in blk["value"]:
                    v = _num(p["value"])
                    if v is not None and v > -999000:
                        acc.add(f"USGS_{site}", f"USGS streamflow {name} (ft3/s)",
                                _hour(datetime.fromisoformat(p["dateTime"])), v)


def _asos(acc, per_state=int(os.environ.get("HOURLY_ASOS_PER_STATE", 2))):
    """ASOS airport observations from the Iowa Environmental Mesonet, UTC."""
    from datetime import date as _d, datetime, timezone
    a, b = _d.fromisoformat(HOURLY_START), _d.fromisoformat(HOURLY_END)
    for st in _US_STATES:
        gj = json.loads(_get(f"https://mesonet.agron.iastate.edu/geojson/network/{st}_ASOS.geojson"))
        ids = sorted(f["id"] for f in gj["features"])
        pick = ids[::max(1, len(ids) // per_state)][:per_state]
        q = "&".join(f"station={s}" for s in pick)
        txt = _get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=tmpf&data=sknt&data=mslp"
                   f"&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3"
                   f"&year1={a.year}&month1={a.month}&day1={a.day}&year2={b.year}&month2={b.month}&day2={b.day}")
        for r in csv.DictReader(io.StringIO(txt)):
            h = _hour(datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc))
            for col, label in (("tmpf", "temperature (F)"), ("sknt", "wind speed (knots)"), ("mslp", "sea-level pressure (hPa)")):
                acc.add(f"ASOS_{r['station']}_{col}", f"ASOS {r['station']} ({st}) {label}", h, _num(r[col]))


def _iter_hourly_mix():
    min_ch = ARMS["hourly-mix"]["min_changes"]
    cache = os.path.join(fred._CACHE, "hourly_mix")
    os.makedirs(cache, exist_ok=True)
    grid = _hours()
    for name, fn in (("nyiso", _nyiso), ("aemo", _aemo), ("elexon", _elexon), ("usgs", _usgs), ("asos", _asos)):
        path = os.path.join(cache, f"{name}_{HOURLY_START}_{HOURLY_END}.json")
        if os.path.exists(path):
            data = json.load(open(path))
        else:
            acc = _Acc()
            fn(acc)
            data = acc.dump()
            json.dump(data, open(path, "w"))
        for sid in sorted(data):
            v = data[sid]["v"]
            if sum(h in v for h in grid) < 0.95 * len(grid):
                continue
            levels, last = [], None
            for h in grid:
                last = v.get(h, last)
                if last is not None:
                    levels.append((h, last))
            ch = fred._to_changes(levels)
            if len(ch) >= min_ch:
                yield sid, data[sid]["title"], ch


def _iter_m4_hourly():
    min_ch = ARMS["m4-hourly"]["min_changes"]
    if not os.path.exists(_M4_CACHE):
        os.makedirs(fred._CACHE, exist_ok=True)
        with urllib.request.urlopen(_M4_URL, timeout=120) as r, \
                open(_M4_CACHE, "wb") as f:
            f.write(r.read())
    with open(_M4_CACHE, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0] == "V1":
                continue
            sid = row[0].strip('"')
            vals = [float(v) for v in row[1:] if v not in ("", "NA")]
            levels = [(str(i), v) for i, v in enumerate(vals)]
            ch = fred._to_changes(levels)
            if len(ch) >= min_ch:
                yield sid, "M4 hourly", ch


def _daily_econ(n):
    """First n daily econ series (offline cache if present), for the null arms."""
    import fred_universe as fu
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "preds", "_corpus_daily.jsonl")
    if os.path.exists(cache):
        rows = (json.loads(line) for line in open(cache))
        src = ((r["sid"], r["title"], r["ch"]) for r in rows)
    else:
        src = _iter_fred("daily", 4000)
    k = 0
    for sid, title, ch in src:
        if fu.asset_class(title or "") in ("equity", "fx", "commodity"):
            continue
        yield sid, title, ch
        k += 1
        if k >= n:
            return


def _iter_null(arm):
    import random
    import zlib
    for sid, title, ch in _daily_econ(NULL_N):
        g = random.Random(zlib.crc32(f"{arm}:{sid}".encode()))
        n = len(ch)
        if arm == "perm-daily":
            x = list(ch)
            g.shuffle(x)
        elif arm == "null-gauss":
            x = [g.gauss(0.0, 1.0) for _ in range(n)]
        elif arm == "null-t4":
            x = [g.gauss(0.0, 1.0) / (g.gammavariate(2.0, 2.0) / 4.0) ** 0.5 for _ in range(n)]
        else:
            x = [g.expovariate(1.0) - g.expovariate(1.0) for _ in range(n)]
        yield f"{arm}:{sid}", title, x


def iter_arm(arm, limit=1000):
    """Yield (sid, title, changes) for a named corpus arm."""
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; have {sorted(ARMS)}")
    if arm in ("null-gauss", "null-t4", "null-laplace", "perm-daily"):
        yield from _iter_null(arm)
    elif arm == "m4-hourly":
        yield from _iter_m4_hourly()
    elif arm == "daily-fiscal":
        yield from _iter_dts()
    elif arm == "hourly-mix":
        yield from _iter_hourly_mix()
    else:
        yield from _iter_fred(arm, limit)


if __name__ == "__main__":
    import sys
    arm = sys.argv[1] if len(sys.argv) > 1 else "monthly"
    n = 0
    for sid, title, ch in iter_arm(arm, limit=int(os.environ.get("CORPUS_LIMIT", 50))):
        n += 1
        print(f"{sid:24s} n_changes={len(ch):5d}  {title[:60]}")
    print(f"[{arm}] {n} qualifying series")
