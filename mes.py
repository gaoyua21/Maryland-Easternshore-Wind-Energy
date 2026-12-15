"""
mes.py - shared functions of the MES paper notebooks 01_model_levels to 08_courage_validation.

Runs: WRF 4.8 with the Fitch wind farm scheme. NWF has no turbines, WF_ES the Eastern Shore farm (559 x 6 MW,
hub 119 m), WF_OS the offshore farm (114 x 15 MW, hub 150 m), WF_ESOS both. Output every 10 min, the hourly
files in the same directory (windfarm_opt = 1, windfarm_tke_factor = 1.0, windfarm_induction = 1, the WRF 4.8
default). The June runs with the suffix _tke025 and _tke0 repeat the three WF runs with windfarm_tke_factor 0.25 and
0 (06_tke_sensitivity); the runs with the suffix _PAX49 repeat WF_ES and WF_ESOS with the Eastern Shore layout cut
to the turbines allowed near the Patuxent River Naval Air Station (07_pax49). Hub-height wind = the model-level wind
speed interpolated linearly in height AGL. The Fitch scheme interpolates the wind of a turbine cell to hub height the
same way, corrects it for the induction of the rotor (windfarm_induction = 1) before it reads the power and thrust
coefficients from the table, and spreads the momentum and TKE changes over the model levels of the rotor layer. Here
the hub-height wind is the diagnostic of the paper and the input of the no-wake reference; the NWF wind has no
turbine in it, so the reference reads the table at that wind as it is. A value that is not finite is a missing value
everywhere: left out of means, counted, never replaced by zero.
"""
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from netCDF4 import Dataset, chartostring

# ------------------------------------------------------------------------------------------------- the events
CASES = {  # case8: first and last hourly wrfout, UTC. The first SPINUP hours are spin-up and are left out everywhere
    "20250124": ("2025-01-21 00:00", "2025-01-24 00:00"),
    "20250626": ("2025-06-21 00:00", "2025-06-27 00:00"),
    "20260701": ("2026-06-30 00:00", "2026-07-04 00:00"),
}
SPINUP = 24
EVENT_DAYS = {  # whole days in Eastern time (EPT), both included: the window of Table 1 and of the stress hours
    "20250124": ("2025-01-22", "2025-01-23"),
    "20250626": ("2025-06-22", "2025-06-26"),
    "20260701": ("2026-07-01", "2026-07-03"),
}
EVENT_LABEL = {"20250124": "22-23 Jan 2025 cold snap", "20250626": "22-26 Jun 2025 heat dome",
               "20260701": "1-3 Jul 2026 heat wave"}
EVENT_SHORT = {"20250124": "Jan 2025\ncold snap", "20250626": "Jun 2025\nheat dome", "20260701": "Jul 2026\nheat wave"}   # tick labels
LOCAL = {"20250124": (-5, "EST"), "20250626": (-4, "EDT"), "20260701": (-4, "EDT")}     # local time, hours from UTC
HEIGHTS = [119.0, 150.0]            # m AGL, the two hub heights. Every WF run is analysed at both
HUB_OF_FARM = {"ES": 119.0, "OS": 150.0}    # the hub height of the turbines of each farm
STEP = pd.Timedelta(minutes=10)     # the wrfout interval. Wind statistics use the samples t0 to t1 - STEP, six per hour
RHO = 1.23                          # kg/m3, the constant air density of module_wind_fitch.F
FARM_OF_MW = {6.0: "ES", 15.0: "OS"}    # nominal MW of the turbine table -> farm
MW_OF_FARM = {farm: mw for mw, farm in FARM_OF_MW.items()}     # farm -> nominal MW of one turbine, for the capacity


def window(case8):
    """Analysis window of a run, UTC: from the end of the spin-up to the last output hour. Energy integrals use both
    ends; wind statistics use t0 to t1 - STEP, so that every hour has six 10-minute samples."""
    first, last = CASES[case8]
    return pd.Timestamp(first) + pd.Timedelta(hours=SPINUP), pd.Timestamp(last)


def event_window(case8):
    """The event days as hours in UTC: the first and the last hour beginning."""
    d0, d1 = EVENT_DAYS[case8]
    ept = pd.DatetimeIndex([f"{d0} 00:00", f"{d1} 23:00"]).tz_localize("America/New_York")
    return ept.tz_convert("UTC").tz_localize(None)


def to_ept(index):
    """Hour beginning in UTC -> Eastern prevailing time (EST or EDT), naive."""
    return pd.DatetimeIndex(index).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)


# ------------------------------------------------------------------------------------------------- turbines
def read_turbine_table(path):
    """A turbine table, wind-turbine-1.tbl or wind-turbine-2.tbl -> dict(hub, diameter, nominal_mw, area, cutin, cutout, curve[ws, ct, kw, cp])."""
    lines = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    n = int(lines[0][0])
    hub, dia, stc, nominal = (float(v) for v in lines[1][:4])
    curve = pd.DataFrame([[float(v) for v in l[:3]] for l in lines[2:2 + n]], columns=["ws", "ct", "kw"])
    area = np.pi / 4 * dia ** 2
    curve["cp"] = curve.kw * 1000.0 / (0.5 * RHO * curve.ws ** 3 * area)       # as module_wind_fitch.F derives it
    return dict(hub=hub, diameter=dia, nominal_mw=nominal, area=area, curve=curve,
                cutin=float(curve.ws.iloc[0]), cutout=float(curve.ws.iloc[-1]))


def read_turbines(rundir):
    """windturbines.txt (lat lon type, one turbine per line) and the turbine tables of a WF run.
    Returns (turbines with lat, lon, type, farm; {type: table})."""
    rundir = Path(rundir)
    rows = [l.split() for l in (rundir / "windturbines.txt").read_text().splitlines() if l.strip()]
    tur = pd.DataFrame({"lat": [float(r[0]) for r in rows], "lon": [float(r[1]) for r in rows],
                        "type": [int(float(r[2])) for r in rows]})
    tables = {k: read_turbine_table(rundir / f"wind-turbine-{k}.tbl") for k in sorted(tur.type.unique())}
    tur["farm"] = [FARM_OF_MW[tables[k]["nominal_mw"]] for k in tur.type]
    return tur, tables


def fitch_power_w(table, ws, endpoint_policy="zero"):
    """Power (W) of one turbine as module_wind_fitch.F computes it: 0.5 rho V^3 A Cp(V), Cp linear between the
    table rows, missing (NaN) where the wind speed is not finite. endpoint_policy says what happens at the first and
    the last wind speed of the table, the cut-in and the cut-out: "zero", the rule of the scheme, gives zero power at
    and outside them; "keep" keeps the power of the table at both and gives zero outside them. The two differ only
    where the wind speed equals an end of the table exactly."""
    c = table["curve"]
    ws = np.asarray(ws, float)
    p = 0.5 * RHO * ws ** 3 * table["area"] * np.interp(ws, c.ws.values, c.cp.values)
    if endpoint_policy == "zero":
        outside = (ws <= table["cutin"]) | (ws >= table["cutout"])
    else:
        outside = (ws < table["cutin"]) | (ws > table["cutout"])
    return np.where(~np.isfinite(ws), np.nan, np.where(outside, 0.0, p))


# ------------------------------------------------------------------------------------------------- wrfout
# wrf-python is imported inside the functions that read wrfout files, so 02_events runs without it
def wrfout_time(path):
    """The time of a wrfout file, from its name wrfout_d01_YYYY-MM-DD_HH:MM:SS."""
    return pd.to_datetime(Path(path).name[11:], format="%Y-%m-%d_%H:%M:%S")


def wrfout_path(rundir, t):
    return Path(rundir) / f"wrfout_d01_{pd.Timestamp(t):%Y-%m-%d_%H:%M:%S}"


def at_heights(field, z, heights):
    """A model-level field interpolated linearly in height to the heights AGL -> (height, y, x) float32.
    wrf.interplevel gives a missing value where a model level lies exactly at a target height: its Fortran routine
    DINTERP3DZ looks for the level strictly below and the level strictly above. There the value of that level is the
    interpolated value, and it is taken when it is finite. Only this exact-height case is treated; no tolerance.
    squeeze=False keeps the height dimension when one height is asked for."""
    import wrf
    out = np.ma.filled(wrf.to_np(wrf.interplevel(field, z, list(heights), squeeze=False)), np.nan)
    for k, h in enumerate(heights):
        exact = wrf.to_np(field.where(z == h).sum("bottom_top", min_count=1))      # the level at h, where there is one
        out[k] = np.where(np.isnan(out[k]) & np.isfinite(exact), exact, out[k])
    return out.astype("float32")


def hub_speed(path, heights=HEIGHTS):
    """Wind speed (m/s) at the heights AGL: the model-level wind speed interpolated linearly in height.
    Returns (height, y, x) float32."""
    import wrf
    with Dataset(path) as nc:
        z = wrf.getvar(nc, "height_agl", units="m")
        wspd = wrf.getvar(nc, "wspd_wdir", units="m s-1")[0]
        return at_heights(wspd, z, heights)


def hub_wind(path, heights=HEIGHTS):
    """Wind speed and the earth-relative u and v (m/s) at the heights AGL, in one read of the file.
    Returns (speed, u, v), each (height, y, x) float32."""
    import wrf
    with Dataset(path) as nc:
        z = wrf.getvar(nc, "height_agl", units="m")
        wspd = wrf.getvar(nc, "wspd_wdir", units="m s-1")[0]
        uv = wrf.getvar(nc, "uvmet", units="m s-1")
        return tuple(at_heights(f, z, heights) for f in (wspd, uv[0], uv[1]))


def parallel(func, items, workers):
    """func over the items in order, on `workers` processes when workers > 1 (forked, so it works inside a notebook)."""
    if workers <= 1:
        return [func(x) for x in items]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(func, items, chunksize=4)


def hub_wind_cache(rundir, uv=False, workers=1):
    """Hub-height wind at every output time of a run -> Dataset (time, height, y, x) with speed, and u and v when uv is
    True (the NWF runs, for wind barbs), with lat, lon, the land mask and the projection of the grid, so the file can
    be drawn on its own. This is the slow step: every wrfout of the run is read once, on `workers` cores."""
    files = sorted(Path(rundir).glob("wrfout_d01_*"))
    names = ("speed", "u", "v") if uv else ("speed",)
    fields = parallel(hub_wind if uv else hub_speed, files, workers)
    fields = fields if uv else [(a,) for a in fields]
    data = {n: np.stack([f[k] for f in fields]) for k, n in enumerate(names)}
    geo = grid_info(files[0])
    ds = xr.Dataset({n: (("time", "height", "y", "x"), a) for n, a in data.items()},
                    coords={"time": [wrfout_time(f) for f in files], "height": HEIGHTS, "lat": (("y", "x"), geo["lat"]),
                            "lon": (("y", "x"), geo["lon"]), "land": (("y", "x"), geo["land"])})
    ds.attrs.update(geo["proj"], dx_km=geo["dx_km"], run=Path(rundir).name)
    return ds


def read_power(path):
    """POWER (W) of one wrfout, (y, x): the sum over the turbines in each cell."""
    with Dataset(path) as nc:
        return np.array(nc["POWER"][0], dtype="float64")


PROJ_ATTRS = ("TRUELAT1", "TRUELAT2", "STAND_LON", "MOAD_CEN_LAT")     # what lambert() needs, kept in the data files


def grid_info(path):
    """lat, lon, land mask, dx (km) and the Lambert projection attributes of the domain."""
    import wrf
    with Dataset(path) as nc:
        ter = wrf.getvar(nc, "ter", units="m")
        lat, lon = wrf.latlon_coords(ter)
        return dict(lat=wrf.to_np(lat), lon=wrf.to_np(lon), land=np.array(nc["LANDMASK"][0]), dx_km=float(nc.DX) / 1000.0,
                    proj={a: float(getattr(nc, a)) for a in PROJ_ATTRS})


def lambert(attrs):
    """The cartopy projection of the WRF domain from its Lambert attributes (as wrf.get_cartopy builds it)."""
    import cartopy.crs as ccrs
    globe = ccrs.Globe(ellipse="sphere", semimajor_axis=6370000.0, semiminor_axis=6370000.0)
    return ccrs.LambertConformal(central_longitude=attrs["STAND_LON"], central_latitude=attrs["MOAD_CEN_LAT"],
                                 standard_parallels=(attrs["TRUELAT1"], attrs["TRUELAT2"]), globe=globe)


def turbine_cells(path, tur):
    """The grid cell (x, y, 0-based) of every turbine, as the Fitch scheme places them (wrf.ll_to_xy)."""
    import wrf
    with Dataset(path) as nc:
        xy = np.atleast_2d(wrf.to_np(wrf.ll_to_xy(nc, tur.lat.values, tur.lon.values, as_int=True)))
    t = tur.copy()
    t["x"], t["y"] = xy[0].astype(int), xy[1].astype(int)
    return t


def column_levels(path, lat, lon):
    """The model levels of the grid column nearest to a site, from one wrfout: the mass levels (height_agl) and the
    interfaces (zstag) in m above the model terrain with their eta values (ZNU, ZNW), and the cell, its coordinates,
    its terrain height, its land mask and the time written inside the file."""
    import wrf
    with Dataset(path) as nc:
        x, y = (int(v) for v in wrf.ll_to_xy(nc, lat, lon, meta=False))
        ny, nx = nc["XLAT"].shape[1:]
        if not (0 <= x < nx and 0 <= y < ny):                     # ll_to_xy does not check this itself
            raise ValueError(f"site {lat}, {lon} is outside the grid: x={x}, y={y}")
        mass = np.ma.filled(wrf.getvar(nc, "height_agl", meta=False), np.nan)[:, y, x]        # a masked level becomes NaN
        interface = np.ma.filled(wrf.getvar(nc, "zstag", msl=False, meta=False), np.nan)[:, y, x]
        return dict(x=x, y=y, grid_lat=float(nc["XLAT"][0, y, x]), grid_lon=float(nc["XLONG"][0, y, x]),
                    hgt_m=float(nc["HGT"][0, y, x]), land=float(nc["LANDMASK"][0, y, x]), mass=mass, interface=interface,
                    znu=np.array(nc["ZNU"][0]), znw=np.array(nc["ZNW"][0]),
                    time_inside=pd.Timestamp(str(chartostring(nc["Times"][:])[0]).replace("_", " ")))


def levels_at_cells(path, ys, xs):
    """The mass-level heights (m above the model terrain) of many grid cells from one wrfout -> (level, cell)."""
    import wrf
    ys, xs = np.asarray(ys), np.asarray(xs)
    with Dataset(path) as nc:
        ny, nx = nc["XLAT"].shape[1:]
        if not ((0 <= ys) & (ys < ny) & (0 <= xs) & (xs < nx)).all():
            raise ValueError("a cell is outside the grid")
        return np.ma.filled(wrf.getvar(nc, "height_agl", meta=False), np.nan)[:, ys, xs]      # a masked level becomes NaN


def site_wind(path, sites, heights):
    """Wind speed and the earth-relative u and v (m/s) at the heights above ground of the grid column nearest to
    each site, from one wrfout: the model-level values of that column interpolated linearly in height, as at_heights
    does for the whole grid. sites: {name: (lat, lon)}. Returns {name: (speed, u, v)}, each (height,) float32."""
    import wrf
    out = {}
    with Dataset(path) as nc:
        z = np.ma.filled(wrf.getvar(nc, "height_agl", units="m", meta=False), np.nan)
        wspd = np.ma.filled(wrf.getvar(nc, "wspd_wdir", units="m s-1", meta=False)[0], np.nan)
        uv = np.ma.filled(wrf.getvar(nc, "uvmet", units="m s-1", meta=False), np.nan)
        for name, (lat, lon) in sites.items():
            x, y = (int(v) for v in wrf.ll_to_xy(nc, lat, lon, meta=False))
            out[name] = tuple(np.interp(heights, z[:, y, x], f[:, y, x]).astype("float32") for f in (wspd, uv[0], uv[1]))
    return out


def farm_masks(tur, shape):
    """{farm: boolean (y, x) mask of its turbine cells}."""
    masks = {}
    for farm, t in tur.groupby("farm"):
        masks[farm] = np.zeros(shape, bool)
        masks[farm][t.y.values, t.x.values] = True
    return masks


def farm_power_10min(rundir, masks, workers=1):
    """Farm power (MW) at every output time of a WF run: POWER summed over the turbine cells of each farm, and the total."""
    files = sorted(Path(rundir).glob("wrfout_d01_*"))
    rows = {wrfout_time(f): {f"{farm}_MW": p[m].sum() / 1e6 for farm, m in masks.items()}
            for f, p in zip(files, parallel(read_power, files, workers))}
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("time")
    df["TOTAL_MW"] = df.sum(axis=1, skipna=False)        # no total when a farm is missing
    return df


def nowake_mw(nwf, tur, tables, endpoint_policy="zero"):
    """No-wake reference (MW) of each farm and the total: the turbine table at the NWF wind at hub height in the
    cell of every turbine. nwf: DataArray (time, height, y, x) of the NWF
    hub-height wind speed. tur: turbines with x, y, type, farm. A turbine cell whose wind is not finite makes the
    value of its farm missing at that time. endpoint_policy as in fitch_power_w."""
    out = {}
    for farm, t in tur.groupby("farm"):
        p = np.zeros(nwf.sizes["time"])
        for k, tk in t.groupby("type"):
            v = nwf.sel(height=tables[k]["hub"]).values[:, tk.y.values, tk.x.values]      # (time, turbine)
            p = p + fitch_power_w(tables[k], v, endpoint_policy).sum(axis=1)
        out[f"{farm}_MW"] = p / 1e6
    df = pd.DataFrame(out, index=pd.DatetimeIndex(nwf.time.values, name="time"))
    df["TOTAL_MW"] = df.sum(axis=1, skipna=False)        # no total when a farm is missing
    return df


# ------------------------------------------------------------------------------------------------- PJM
PJM_TIME = "%m/%d/%Y %I:%M:%S %p"          # Data Miner 2 export, e.g. 1/22/2025 11:00:00 AM, hour beginning


def read_pjm(folder):
    """The Data Miner 2 files of one event (every *.csv in the folder, any names) -> hourly table indexed by the hour
    beginning in UTC: RTO, BGE (load area BC) and DPL (DPLCO + EASTON) zone load in MW, BGE and DPL real-time LMP."""
    frames = [pd.read_csv(f) for f in sorted(Path(folder).glob("*.csv"))]
    load = pd.concat([f for f in frames if "load_area" in f])
    lmp = pd.concat([f for f in frames if "total_lmp_rt" in f])
    load = load.pivot_table(index=pd.to_datetime(load.datetime_beginning_utc, format=PJM_TIME), columns="load_area", values="mw")
    lmp = lmp.pivot_table(index=pd.to_datetime(lmp.datetime_beginning_utc, format=PJM_TIME), columns="pnode_name", values="total_lmp_rt")
    return pd.DataFrame({"rto_load_mw": load.RTO, "bge_load_mw": load.BC, "dpl_load_mw": load.DPLCO + load.EASTON,
                         "bge_rt_lmp": lmp.BGE, "dpl_rt_lmp": lmp.DPL}).rename_axis("time_utc")


def read_stress_hours(path):
    """data/stress_hours.csv -> DataFrame indexed by the hour beginning (UTC) with the event (case8) column."""
    return pd.read_csv(path, parse_dates=["time_utc", "time_ept"], dtype={"event": str}).set_index("time_utc")


# ------------------------------------------------------------------------------------------------- energy, cache
TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz        # numpy 2 or numpy 1


def window_energy(mw, t0, t1, cap_mw):
    """Energy between t0 and t1 from a power series (MW at any interval): trapezoid in time -> MWh, mean MW and
    capacity factor."""
    s = mw.loc[t0:t1]
    hours = (s.index - s.index[0]) / pd.Timedelta(hours=1)
    mwh = float(TRAPEZOID(s.values, hours))
    return dict(MWh=mwh, mean_MW=mwh / hours[-1], CF=mwh / hours[-1] / cap_mw)


def cached(path, make):
    """The file if it exists, else make() written there. csv: a DataFrame with a time index. nc: a Dataset."""
    path = Path(path)
    if not path.exists():
        made = make()
        made.to_csv(path) if path.suffix == ".csv" else made.to_netcdf(path)
    return pd.read_csv(path, index_col=0, parse_dates=True) if path.suffix == ".csv" else xr.load_dataset(path)


def latex_table(df, path, decimals=2):
    """Write df as a LaTeX tabular with the rules of the booktabs package: the index as the first column, the columns
    right-aligned, floats with `decimals` decimals, anything else as it is. Two-level columns give a grouped header,
    a \\multicolumn per group with a \\cmidrule under it, and the second level below. Column labels are written as
    they are, so a label may hold LaTeX, as $\\alpha=1$ or Loss (\\%)."""
    lines = [r"\begin{tabular}{l" + "r" * len(df.columns) + "}", r"\toprule"]
    if isinstance(df.columns, pd.MultiIndex):
        groups = []                                     # [label, number of columns] of each run of the first level
        for first, _ in df.columns:
            if groups and groups[-1][0] == first:
                groups[-1][1] += 1
            else:
                groups.append([first, 1])
        lines.append(" & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{label}}}" for label, n in groups) + r" \\")
        start, rules = 2, []
        for label, n in groups:
            rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
            start += n
        lines.append("".join(rules))
        lines.append(" & ".join([df.index.name or ""] + [str(second) for _, second in df.columns]) + r" \\")
    else:
        lines.append(" & ".join([df.index.name or ""] + [str(c) for c in df.columns]) + r" \\")
    lines.append(r"\midrule")
    for row in df.itertuples(index=True, name=None):
        lines.append(" & ".join(f"{v:.{decimals}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------- figures
COLORS = {"NWF": "grey", "WF_ES": "tab:orange", "WF_OS": "tab:blue", "WF_ESOS": "indigo",
          "ES": "tab:orange", "OS": "tab:blue", "TOTAL": "indigo",
          "LMP": "tab:red", "LOAD": "black", "STRESS": "gold",
          "DPL": "tab:red", "BGE": "teal"}                    # Fig. 1: one color per PJM zone
LABELS = {"NWF": "No-farm run", "WF_ES": "Eastern Shore only", "WF_OS": "Offshore only", "WF_ESOS": "Combined run",
          "ES": "Eastern Shore farm", "OS": "Offshore farm", "TOTAL": "Both farms",
          "RTO_LOAD": "PJM RTO load", "DPL_LOAD": "DPL zone load", "DPL_LMP": "DPL real-time LMP",
          "DPL": "DPL zone", "BGE": "BGE zone", "STRESS": "Stress hours", "CAPACITY": "Installed capacity of the run"}
GRID = "lightgrey"


def tick_step(t0, t1):
    """Hours between the time ticks of a window: 3, 6 or 12."""
    hours = (pd.Timestamp(t1) - pd.Timestamp(t0)) / pd.Timedelta(hours=1)
    return 3 if hours <= 24 else 6 if hours <= 48 else 12


def utc_axis(ax, t0, t1):
    """x axis in UTC from t0 to t1, the date on the first and the last tick."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)

    def tick(x, pos):
        t = pd.Timestamp(mdates.num2date(x)).tz_localize(None).round("min")
        return f"{t:%H}\n{t:%d %b}" if t in (t0, t1) else f"{t:%H}"
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, tick_step(t0, t1))))
    ax.xaxis.set_major_formatter(FuncFormatter(tick))
    ax.set_xlabel("UTC")


def local_axis(ax, case8, t0, t1):
    """A second x axis on top in local time (EST or EDT), ticks at the same spacing as the UTC axis."""
    off, name = LOCAL[case8]
    top = ax.secondary_xaxis("top", functions=(lambda x: x + off / 24.0, lambda x: x - off / 24.0))
    top.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, tick_step(t0, t1))))
    top.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    top.set_xlabel(f"{name} (UTC {off:+d} h)")
    return top


def time_label(t, case8, minutes=False):
    """'2025-01-22 11 UTC (22 Jan 06 EST)' for a figure title, with the minutes when asked. The local time has its
    own date because the local day differs from the UTC day in the first hours of a UTC day."""
    off, name = LOCAL[case8]
    hm = "%H:%M" if minutes else "%H"
    local = t + pd.Timedelta(hours=off)
    return f"{t:%Y-%m-%d} {t:{hm}} UTC ({local:%-d %b} {local:{hm}} {name})"


def shade_hours(ax, hours):
    """Yellow background on the given hours (hour beginning): the stress hours of an event."""
    for h in hours:
        ax.axvspan(h, h + pd.Timedelta(hours=1), color=COLORS["STRESS"], alpha=0.45, lw=0)


def stress_patch():
    """Legend entry of the yellow background."""
    return Patch(color=COLORS["STRESS"], alpha=0.45, label=LABELS["STRESS"])


def map_axes(ax, lon, lat, land, zoom, left=True, bottom=True):
    """Dress a cartopy axes on the model grid: coast from the land mask, the extent zoom = (lon0, lon1, lat0, lat1),
    lat labels on the left and lon labels at the bottom when asked."""
    import cartopy.crs as ccrs
    ax.contour(lon, lat, land, levels=[0.5], colors="k", linewidths=0.4, transform=ccrs.PlateCarree())
    ax.set_extent(zoom, crs=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = gl.rotate_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlocator = gl.ylocator = MultipleLocator(0.5)
    gl.xlabel_style = gl.ylabel_style = {"size": 8}
    return ax


def wake_map(ax, lon, lat, deficit, tur, uv=None, dx_km=1.0, vlim=2.0, barb_km=30.0, contour=False):
    """WF minus NWF hub-height wind speed (m/s) on the map: RdBu_r within +-vlim, the turbines as dots, NWF wind barbs
    in knots every barb_km (30 km gives about 8 by 8 barbs on the 255 km domain, closer than that they hide the
    colors). With contour=True the -1 m/s line of the deficit is drawn on top; by default the colors alone show it.
    Returns the mesh for a colorbar."""
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    m = ax.pcolormesh(lon, lat, deficit, cmap="RdBu_r", vmin=-vlim, vmax=vlim, transform=pc)
    if contour:
        ax.contour(lon, lat, deficit, levels=[-1.0], colors="k", linewidths=0.5, linestyles="solid", transform=pc)
    ax.scatter(tur.lon, tur.lat, s=1.0, c="k", linewidths=0, transform=pc)
    if uv is not None:
        barbs(ax, lon, lat, uv, dx_km, barb_km)
    return m


def barbs(ax, lon, lat, uv, dx_km, barb_km, color="black", outline=None):
    """NWF wind barbs in knots, one every barb_km, from the earth-relative u and v (m/s). With outline, the barbs
    get an edge of that color so they stay readable on a colored map."""
    import cartopy.crs as ccrs
    from matplotlib.patheffects import withStroke
    step = int(round(barb_km / dx_km))
    k = slice(step // 2, None, step)
    b = ax.barbs(lon[k, k], lat[k, k], uv[0][k, k] * 1.94384, uv[1][k, k] * 1.94384, length=5, linewidth=0.5,
                 color=color, transform=ccrs.PlateCarree())
    if outline is not None:
        b.set_path_effects([withStroke(linewidth=1.8, foreground=outline)])
    return b


def wind_map(ax, lon, lat, speed, tur, uv, dx_km=1.0, vmax=25.0, barb_km=30.0):
    """NWF hub-height wind speed (m/s) on the map: viridis from 0 to vmax, the turbines as dots, white wind barbs in
    knots every barb_km with a black edge. Returns the mesh for a colorbar."""
    import cartopy.crs as ccrs
    m = ax.pcolormesh(lon, lat, speed, cmap="viridis", vmin=0.0, vmax=vmax, transform=ccrs.PlateCarree())
    ax.scatter(tur.lon, tur.lat, s=1.0, c="k", linewidths=0, transform=ccrs.PlateCarree())
    barbs(ax, lon, lat, uv, dx_km, barb_km, color="w", outline="k")
    return m


def mp4(frames_dir, out, fps=6):
    """The png frames of a directory, in name order, into an mp4 with ffmpeg."""
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-pattern_type", "glob",
                    "-i", str(Path(frames_dir) / "*.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)


def zoom_box(tur, lon, lat):
    """Map extent around the turbines: the turbine box widened to the east, within the domain."""
    return [max(tur.lon.min() - 0.6, lon.min()), min(tur.lon.max() + 0.8, lon.max()),
            max(tur.lat.min() - 0.5, lat.min()), min(tur.lat.max() + 0.5, lat.max())]
