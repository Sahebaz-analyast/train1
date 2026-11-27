"""
Train Schedule Enquiry System  (Sysslan IT Solutions - Data Analysis Internship, capstone)

Single-file Streamlit app.  Put it in the same folder as Dataset1.csv (or in a folder that has
data/Dataset1.csv) and run:

    pip install streamlit pandas numpy
    streamlit run train_enquiry_app.py

Features
  * Journey planner  - direct trains AND trains with one change, filters, sorting, approximate fares,
                       swap button, quick routes, recent searches, CSV download
  * Station board    - every train calling at a station, filtered by time of day, plus where you can go
  * Train lookup     - full timetable of any train with halt times, day of journey and distance
  * Insights         - busiest stations, route-type split, speed and stop statistics
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd

try:  # the logic below also works without Streamlit (used for testing)
    import streamlit as st
    cache_resource = st.cache_resource
except ImportError:  # pragma: no cover
    st = None

    def cache_resource(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
DATA_NAME = "Dataset1.csv"
SHORT_MAX_H, MEDIUM_MAX_H = 6, 12       # route-type thresholds (hours)
ROLLOVER_GAP_MIN = 720                  # clock falling by > 12 h => train crossed midnight
CLASSES = ["1A", "2A", "3A", "SL"]
CLASS_NAMES = {"1A": "AC First", "2A": "AC 2-Tier", "3A": "AC 3-Tier", "SL": "Sleeper"}


# ----------------------------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------------------------
def _minutes(col: pd.Series) -> pd.Series:
    return col.str.slice(0, 2).astype(int) * 60 + col.str.slice(3, 5).astype(int)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Sort stops, clean 00:00 placeholders and compute minutes elapsed since each train's origin
    (adding 24 h each time the clock passes midnight, so multi-day trains are handled)."""
    df = raw.sort_values(["Train_No", "SN"]).reset_index(drop=True).copy()
    df["Arr_Min"] = _minutes(df["Arrival_time"])
    df["Dep_Min"] = _minutes(df["Departure_Time"])
    train = df["Train_No"].to_numpy()
    first = np.r_[True, train[1:] != train[:-1]]
    last = np.r_[train[1:] != train[:-1], True]
    df["Is_First"], df["Is_Last"] = first, last

    arr_el, dep_el = np.zeros(len(df)), np.zeros(len(df))
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(df)]
    A, D = df["Arr_Min"].to_numpy(), df["Dep_Min"].to_numpy()
    for s, e in zip(starts, ends):
        a, d = A[s:e].copy(), D[s:e].copy()
        a[0], d[-1] = d[0], a[-1]
        seq = np.empty(2 * (e - s))
        seq[0::2], seq[1::2] = a, d
        days = np.cumsum(np.r_[0, np.diff(seq) < -ROLLOVER_GAP_MIN])
        el = np.maximum.accumulate(seq + days * 1440 - seq[0])
        arr_el[s:e], dep_el[s:e] = el[0::2], el[1::2]
    df["Arr_El"], df["Dep_El"] = arr_el, dep_el
    df["Origin_Clock"] = df.groupby("Train_No")["Dep_Min"].transform("first")

    arr_na = df["Is_First"] & (df["Arrival_time"] == "00:00:00")
    dep_na = df["Is_Last"] & (df["Departure_Time"] == "00:00:00")
    df["Arr_Txt"] = df["Arrival_time"].str.slice(0, 5).mask(arr_na, "-")
    df["Dep_Txt"] = df["Departure_Time"].str.slice(0, 5).mask(dep_na, "-")
    df["Label"] = df["Station_Name"].str.strip() + " (" + df["Station_Code"] + ")"
    return df


def classify(hours: float) -> str:
    return "Short" if hours <= SHORT_MAX_H else "Medium" if hours <= MEDIUM_MAX_H else "Long"


def build_trains(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Train_No", sort=True)
    t = g.agg(Stops=("SN", "size"), Start_Code=("Station_Code", "first"), End_Code=("Station_Code", "last"),
              Start=("Station_Name", "first"), End=("Station_Name", "last"),
              Distance_km=("Distance", "max"), Duration_Min=("Arr_El", "last"),
              Departs=("Dep_Txt", "first"), Arrives=("Arr_Txt", "last")).reset_index()
    t["Duration_H"] = (t.Duration_Min / 60).round(2)
    t["Speed_kmph"] = (t.Distance_km / t.Duration_H.replace(0, np.nan)).round(1)
    t["Route_Type"] = t.Duration_H.apply(classify)
    t["Run_Days"] = (t.Duration_Min // 1440).astype(int)
    t["Title"] = t.Train_No.astype(str) + "  |  " + t.Start.str.strip() + " → " + t.End.str.strip()
    return t


def build_stations(df: pd.DataFrame) -> pd.DataFrame:
    name = df.groupby("Station_Code")["Station_Name"].agg(lambda x: x.mode().iat[0]).str.strip()
    freq = df.groupby("Station_Code")["Train_No"].nunique()
    s = pd.DataFrame({"Name": name, "Trains": freq}).reset_index()
    s["Label"] = s.Name + " (" + s.Station_Code + ")"
    return s.sort_values(["Trains", "Name"], ascending=[False, True]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Journey logic
# ----------------------------------------------------------------------------------------------
def fmt_dur(minutes: float) -> str:
    m = int(round(minutes))
    d, rem = divmod(m, 1440)
    h, mi = divmod(rem, 60)
    return (f"{d}d " if d else "") + f"{h}h {mi:02d}m"


def day_suffix(offset: int) -> str:
    return f" (+{offset}d)" if offset > 0 else ""


def find_direct(df: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    """Trains that call at `src` and later at `dst`."""
    cols_s = ["Train_No", "SN", "Dep_Txt", "Dep_Min", "Dep_El", "Distance", "Is_First"] + CLASSES
    cols_d = ["Train_No", "SN", "Arr_Txt", "Arr_El", "Distance"] + CLASSES
    s = df.loc[df.Station_Code == src, cols_s]
    d = df.loc[df.Station_Code == dst, cols_d]
    m = s.merge(d, on="Train_No", suffixes=("_s", "_d"))
    m = m[m.SN_s < m.SN_d].copy()
    if m.empty:
        return pd.DataFrame()
    # keep the earliest matching pair for circular trains
    m = m.sort_values(["Train_No", "SN_s", "SN_d"]).drop_duplicates("Train_No")
    m["Minutes"] = m.Arr_El - m.Dep_El
    m["Distance_km"] = m.Distance_d - m.Distance_s
    m["Stops_Between"] = m.SN_d - m.SN_s - 1
    m["Dep_Hour"] = m.Dep_Min // 60
    m["Arrival"] = m.Arr_Txt + m.apply(lambda r: day_suffix(int((r.Dep_Min + r.Minutes) // 1440)), axis=1)
    for c in CLASSES:  # fares in the file are cumulative; origin value (100) is a base figure
        diff = m[c + "_d"] - m[c + "_s"]
        m["Fare_" + c] = np.where(m.Is_First, m[c + "_d"], diff).clip(min=0)
    m["Duration"] = m.Minutes.apply(fmt_dur)
    m = m.rename(columns={"Dep_Txt": "Departure"})
    return m[["Train_No", "Departure", "Arrival", "Duration", "Distance_km", "Stops_Between",
              "Fare_1A", "Fare_2A", "Fare_3A", "Fare_SL", "Minutes", "Dep_Hour"]].reset_index(drop=True)


def reachable_from(df: pd.DataFrame, src: str) -> pd.DataFrame:
    """Stations you can reach on a single train from `src`, with number of trains and distance."""
    s = df.loc[df.Station_Code == src, ["Train_No", "SN", "Distance"]]
    after = df.merge(s, on="Train_No", suffixes=("", "_s"))
    after = after[after.SN > after.SN_s]
    after = after.assign(Km=after.Distance - after.Distance_s)
    return after.groupby("Station_Code").agg(Trains=("Train_No", "nunique"),
                                             Min_Distance_km=("Km", "min")).reset_index()


def find_connections(df: pd.DataFrame, src: str, dst: str, min_wait=20, max_wait=360, limit=150) -> pd.DataFrame:
    """Journeys with exactly one change: train 1 src -> X, train 2 X -> dst, with a waiting time
    between `min_wait` and `max_wait` minutes at X."""
    s = df.loc[df.Station_Code == src, ["Train_No", "SN", "Dep_Min", "Dep_El", "Distance", "Dep_Txt"]]
    d = df.loc[df.Station_Code == dst, ["Train_No", "SN", "Arr_El", "Distance", "Arr_Txt"]]
    if s.empty or d.empty:
        return pd.DataFrame()
    A = df[df.Train_No.isin(s.Train_No)].merge(s, on="Train_No", suffixes=("", "_s"))
    A = A[(A.SN > A.SN_s) & (A.Station_Code != dst)]
    B = df[df.Train_No.isin(d.Train_No)].merge(d, on="Train_No", suffixes=("", "_d"))
    B = B[(B.SN < B.SN_d) & (B.Station_Code != src)]
    common = np.intersect1d(A.Station_Code.unique(), B.Station_Code.unique())
    if len(common) == 0:
        return pd.DataFrame()
    A = A[A.Station_Code.isin(common)].groupby("Station_Code")
    B = B[B.Station_Code.isin(common)].groupby("Station_Code")
    Ag = {k: v for k, v in A}
    Bg = {k: v for k, v in B}
    parts = []
    for code in common:
        a, b = Ag[code], Bg[code]
        wait = (b.Dep_Min.to_numpy()[None, :] - a.Arr_Min.to_numpy()[:, None]) % 1440
        ok = (wait >= min_wait) & (wait <= max_wait) & (a.Train_No.to_numpy()[:, None] != b.Train_No.to_numpy()[None, :])
        i, j = np.nonzero(ok)
        if len(i) == 0:
            continue
        w = wait[i, j]
        leg1 = a.Arr_El.to_numpy()[i] - a.Dep_El_s.to_numpy()[i]
        leg2 = b.Arr_El_d.to_numpy()[j] - b.Dep_El.to_numpy()[j]
        tot = leg1 + w + leg2
        part = pd.DataFrame({
            "Train_1": a.Train_No.to_numpy()[i], "Departs": a.Dep_Txt_s.to_numpy()[i],
            "Change_At": a.Label.to_numpy()[i], "Arrives_Change": a.Arr_Txt.to_numpy()[i],
            "Wait_Min": w, "Train_2": b.Train_No.to_numpy()[j], "Departs_Change": b.Dep_Txt.to_numpy()[j],
            "Arrives": b.Arr_Txt_d.to_numpy()[j], "Minutes": tot,
            "Distance_km": (a.Distance.to_numpy()[i] - a.Distance_s.to_numpy()[i])
                           + (b.Distance_d.to_numpy()[j] - b.Distance.to_numpy()[j]),
            "Dep_Clock": a.Dep_Min_s.to_numpy()[i],
        })
        parts.append(part.nsmallest(2000, "Minutes"))
    if not parts:
        return pd.DataFrame()
    r = pd.concat(parts, ignore_index=True)
    r = r.sort_values("Minutes").drop_duplicates(["Train_1", "Train_2"]).head(limit).reset_index(drop=True)
    r["Total_Time"] = r.Minutes.apply(fmt_dur)
    r["Wait"] = r.Wait_Min.apply(fmt_dur)
    r["Arrives"] = r.Arrives + ((r.Dep_Clock + r.Minutes) // 1440).astype(int).apply(day_suffix)
    return r[["Train_1", "Departs", "Change_At", "Arrives_Change", "Wait", "Train_2", "Departs_Change",
              "Arrives", "Total_Time", "Distance_km", "Minutes", "Wait_Min", "Dep_Clock"]]


def train_timetable(df: pd.DataFrame, train_no: int) -> pd.DataFrame:
    g = df[df.Train_No == train_no].sort_values("SN").copy()
    g["Halt_Min"] = (g.Dep_El - g.Arr_El).round().astype(int)
    g["Day"] = ((g.Origin_Clock + g.Arr_El) // 1440 + 1).astype(int)
    out = g[["SN", "Label", "Arr_Txt", "Dep_Txt", "Halt_Min", "Day", "Distance"] + CLASSES].rename(columns={
        "SN": "Stop", "Label": "Station", "Arr_Txt": "Arrival", "Dep_Txt": "Departure", "Halt_Min": "Halt (min)",
        "Distance": "Km"})
    return out.reset_index(drop=True)


def station_board(df: pd.DataFrame, code: str, trains: pd.DataFrame) -> pd.DataFrame:
    g = df[df.Station_Code == code][["Train_No", "Arr_Txt", "Dep_Txt", "Arr_Min", "Dep_Min", "Is_First", "Is_Last", "Distance"]]
    g = g.merge(trains[["Train_No", "Start", "End"]], on="Train_No")
    g["Halt (min)"] = ((g.Dep_Min - g.Arr_Min) % 1440).where(~(g.Is_First | g.Is_Last), 0)
    g["Sort_Min"] = np.where(g.Is_Last, g.Arr_Min, g.Dep_Min)
    return g.sort_values("Sort_Min").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Streamlit user interface
# ----------------------------------------------------------------------------------------------
def _find_dataset():
    here = Path(__file__).resolve().parent
    for p in (here / DATA_NAME, here / "data" / DATA_NAME, here.parent / "data" / DATA_NAME,
              Path.cwd() / DATA_NAME, Path.cwd() / "data" / DATA_NAME):
        if p.exists():
            return p
    return None


@cache_resource(show_spinner="Loading and preparing the dataset (one-time)...")
def load_everything(source):
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    raw = pd.read_csv(source, encoding="utf-8-sig")
    df = prepare(raw)
    return df, build_trains(df), build_stations(df)


def _set_pair(src_label, dst_label):
    st.session_state["src"], st.session_state["dst"] = src_label, dst_label


def _swap():
    st.session_state["src"], st.session_state["dst"] = st.session_state["dst"], st.session_state["src"]


def main():
    st.set_page_config(page_title="Train Enquiry System", page_icon="🚆", layout="wide")
    st.title("🚆 Train Schedule Enquiry System")
    st.caption("Sysslan IT Solutions · Data Analysis Internship · plan journeys, browse stations and trains")

    path = _find_dataset()
    if path is None:
        up = st.sidebar.file_uploader(f"Upload {DATA_NAME}", type="csv")
        if up is None:
            st.warning(f"`{DATA_NAME}` was not found next to this file. Upload it in the sidebar to start.")
            st.stop()
        df, trains, stations = load_everything(up.getvalue())
    else:
        df, trains, stations = load_everything(str(path))

    label_of = dict(zip(stations.Station_Code, stations.Label))
    code_of = {v: k for k, v in label_of.items()}
    labels_by_name = sorted(label_of.values())

    # ---- sidebar -------------------------------------------------------------------------
    st.sidebar.header("Dataset")
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Trains", f"{len(trains):,}")
    c2.metric("Stations", f"{len(stations):,}")
    st.sidebar.header("Change-over settings")
    min_wait = st.sidebar.slider("Minimum wait at change (min)", 5, 120, 20, 5)
    max_wait = st.sidebar.slider("Maximum wait at change (hours)", 1, 12, 6) * 60
    st.sidebar.header("Recent searches")
    hist = st.session_state.setdefault("history", [])
    if not hist:
        st.sidebar.caption("Your searches will appear here.")
    for k, (a, b) in enumerate(hist[:6]):
        st.sidebar.button(f"{a.split(' (')[0]} → {b.split(' (')[0]}", key=f"h{k}", on_click=_set_pair, args=(a, b))

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Journey planner", "🚉 Station board", "🚆 Train lookup", "📊 Insights"])

    # ======================================================================================
    # TAB 1 - Journey planner
    # ======================================================================================
    with tab1:
        default_src = label_of.get("CSMT", stations.Label[0])
        default_dst = label_of.get("KYN", stations.Label[1])
        st.session_state.setdefault("src", default_src)
        st.session_state.setdefault("dst", default_dst)
        if st.session_state["src"] not in code_of:
            st.session_state["src"] = default_src

        only_reach = st.checkbox("Only list destinations reachable directly from the source", value=False)
        if only_reach:
            reach = reachable_from(df, code_of[st.session_state["src"]])
            opts = sorted(label_of[c] for c in reach.Station_Code if c in label_of) or labels_by_name
        else:
            opts = labels_by_name
        if st.session_state["dst"] not in opts:
            st.session_state["dst"] = opts[0]

        a, mid, b = st.columns([5, 1, 5])
        src_label = a.selectbox("From (type to search)", labels_by_name, key="src")
        mid.write("")
        mid.write("")
        mid.button("⇄", on_click=_swap, help="Swap source and destination")
        dst_label = b.selectbox("To (type to search)", opts, key="dst")

        # quick routes
        pairs = (trains.groupby(["Start_Code", "End_Code"]).size().rename("n").reset_index()
                 .sort_values("n", ascending=False).head(6))
        st.caption("Popular routes")
        cols = st.columns(len(pairs))
        for k, r in enumerate(pairs.itertuples()):
            if r.Start_Code in label_of and r.End_Code in label_of:
                cols[k].button(f"{label_of[r.Start_Code].split(' (')[0]} → {label_of[r.End_Code].split(' (')[0]}",
                               key=f"q{k}", on_click=_set_pair, args=(label_of[r.Start_Code], label_of[r.End_Code]))

        src, dst = code_of[src_label], code_of[dst_label]
        if src == dst:
            st.warning("Choose two different stations.")
        else:
            if (src_label, dst_label) not in hist:
                hist.insert(0, (src_label, dst_label))
                del hist[8:]

            f1, f2, f3 = st.columns([3, 2, 2])
            win = f1.slider("Departure time window (hour of day)", 0, 24, (0, 24))
            sort_by = f2.selectbox("Sort by", ["Departure time", "Fastest", "Shortest distance", "Cheapest (Sleeper)"])
            cls = f3.selectbox("Fare class", CLASSES, index=3, format_func=lambda c: f"{c} - {CLASS_NAMES[c]}")

            direct = find_direct(df, src, dst)
            if not direct.empty:
                direct = direct[(direct.Dep_Hour >= win[0]) & (direct.Dep_Hour < win[1])]

            st.subheader(f"{src_label.split(' (')[0]} → {dst_label.split(' (')[0]}")
            if direct.empty:
                st.info("No direct train in the chosen time window." if win != (0, 24) else
                        "No direct train between these stations - showing journeys with one change below.")
            else:
                key = {"Departure time": "Departure", "Fastest": "Minutes", "Shortest distance": "Distance_km",
                       "Cheapest (Sleeper)": "Fare_SL"}[sort_by]
                direct = direct.merge(trains[["Train_No", "Start", "End", "Route_Type"]], on="Train_No")
                direct["Runs"] = direct.Start.str.strip() + " → " + direct.End.str.strip()
                direct = direct.sort_values(key).reset_index(drop=True)
                m = st.columns(4)
                m[0].metric("Direct trains", len(direct))
                m[1].metric("Fastest", direct.loc[direct.Minutes.idxmin(), "Duration"])
                m[2].metric("Distance", f"{int(direct.Distance_km.iloc[0])} km")
                m[3].metric(f"Cheapest {cls}", f"₹{int(direct['Fare_' + cls].min())}")
                show = direct[["Train_No", "Runs", "Departure", "Arrival", "Duration", "Distance_km",
                               "Stops_Between", "Fare_" + cls, "Route_Type"]].rename(
                    columns={"Distance_km": "Km", "Stops_Between": "Stops between", "Fare_" + cls: f"Approx. fare {cls} (₹)",
                             "Route_Type": "Type"})
                st.dataframe(show, hide_index=True)
                st.download_button("⬇ Download direct trains (CSV)", show.to_csv(index=False).encode(),
                                   f"direct_{src}_{dst}.csv", "text/csv")
                with st.expander("All fare classes (approximate)"):
                    st.dataframe(direct[["Train_No", "Fare_1A", "Fare_2A", "Fare_3A", "Fare_SL"]].rename(
                        columns={f"Fare_{c}": f"{c} (₹)" for c in CLASSES}), hide_index=True)
                st.caption("Fares are derived from the cumulative class prices in the dataset; treat them as estimates.")

            # one-change journeys
            st.subheader("Journeys with one change" if direct.empty else "Alternatives with one change")
            if direct.empty or st.checkbox("Also show one-change journeys", value=False, key="show_conn"):
                with st.spinner("Searching connections..."):
                    conn = find_connections(df, src, dst, min_wait, max_wait)
                if not conn.empty:
                    conn = conn[(conn.Dep_Clock // 60 >= win[0]) & (conn.Dep_Clock // 60 < win[1])]
                if conn.empty:
                    st.warning("No one-change journey found with the current waiting-time limits. Try a longer maximum wait "
                               "in the sidebar, or check the suggestions below.")
                else:
                    if sort_by == "Shortest distance":
                        conn = conn.sort_values("Distance_km")
                    elif sort_by == "Departure time":
                        conn = conn.sort_values("Dep_Clock")
                    else:
                        conn = conn.sort_values("Minutes")
                    st.success(f"{len(conn)} journey(s) with one change (best 150 shown)")
                    view = conn.drop(columns=["Minutes", "Wait_Min", "Dep_Clock"]).rename(columns={
                        "Train_1": "Train 1", "Departs": "Departs", "Change_At": "Change at", "Arrives_Change": "Arrives there",
                        "Wait": "Wait", "Train_2": "Train 2", "Departs_Change": "Departs there", "Arrives": "Arrives",
                        "Total_Time": "Total time", "Distance_km": "Km"})
                    st.dataframe(view.reset_index(drop=True), hide_index=True)
                    st.download_button("⬇ Download connections (CSV)", view.to_csv(index=False).encode(),
                                       f"connections_{src}_{dst}.csv", "text/csv")

            # suggestions when nothing direct
            if direct.empty:
                with st.expander("💡 Suggestions", expanded=True):
                    back = find_direct(df, dst, src)
                    if not back.empty:
                        st.write(f"**{len(back)} train(s) run in the opposite direction** "
                                 f"({dst_label.split(' (')[0]} → {src_label.split(' (')[0]}). Use the ⇄ button to view them.")
                    reach = reachable_from(df, src).sort_values("Trains", ascending=False).head(10)
                    if not reach.empty:
                        reach["Station"] = reach.Station_Code.map(label_of)
                        st.write("**Popular places you can reach directly from the source:**")
                        st.dataframe(reach[["Station", "Trains", "Min_Distance_km"]].rename(
                            columns={"Min_Distance_km": "Km"}), hide_index=True)
                    else:
                        st.write("No train leaves this station towards another stop (it is only a terminus in the data).")

    # ======================================================================================
    # TAB 2 - Station board
    # ======================================================================================
    with tab2:
        sel = st.selectbox("Station", labels_by_name, index=labels_by_name.index(label_of.get("KYN", labels_by_name[0])), key="board_station")
        code = code_of[sel]
        board = station_board(df, code, trains)
        hours = st.slider("Time of day (hour)", 0, 24, (0, 24), key="board_hours")
        shown = board[(board.Sort_Min // 60 >= hours[0]) & (board.Sort_Min // 60 < hours[1])]
        k = st.columns(4)
        k[0].metric("Trains calling", len(board))
        k[1].metric("Originating here", int(board.Is_First.sum()))
        k[2].metric("Terminating here", int(board.Is_Last.sum()))
        k[3].metric("Direct destinations", len(reachable_from(df, code)))
        st.dataframe(shown[["Train_No", "Start", "End", "Arr_Txt", "Dep_Txt", "Halt (min)"]].rename(
            columns={"Start": "From", "End": "To", "Arr_Txt": "Arrival", "Dep_Txt": "Departure"}), hide_index=True)
        st.write("**Trains per hour of day**")
        per_hour = board.Sort_Min.floordiv(60).value_counts().reindex(range(24), fill_value=0).sort_index()
        st.bar_chart(per_hour)
        with st.expander("Where can I go directly from here?"):
            reach = reachable_from(df, code).sort_values("Trains", ascending=False)
            reach["Station"] = reach.Station_Code.map(label_of)
            st.dataframe(reach[["Station", "Trains", "Min_Distance_km"]].rename(columns={"Min_Distance_km": "Km"}), hide_index=True)

    # ======================================================================================
    # TAB 3 - Train lookup
    # ======================================================================================
    with tab3:
        titles = trains.set_index("Train_No").Title
        typed = st.text_input("Train number (optional - or pick from the list below)", "")
        default_idx = 0
        if typed.strip().isdigit() and int(typed) in titles.index:
            default_idx = titles.index.get_loc(int(typed))
        elif typed.strip():
            st.caption("That number is not in the dataset.")
        tno = st.selectbox("Train", titles.index, index=default_idx, format_func=lambda n: titles[n])
        info = trains[trains.Train_No == tno].iloc[0]
        k = st.columns(5)
        k[0].metric("Stops", int(info.Stops))
        k[1].metric("Distance", f"{int(info.Distance_km)} km")
        k[2].metric("Journey time", fmt_dur(info.Duration_Min))
        k[3].metric("Avg speed", f"{info.Speed_kmph:.0f} km/h" if pd.notna(info.Speed_kmph) else "-")
        k[4].metric("Type", info.Route_Type)
        tt = train_timetable(df, tno)
        st.dataframe(tt, hide_index=True)
        st.download_button("⬇ Download timetable (CSV)", tt.to_csv(index=False).encode(), f"train_{tno}.csv", "text/csv")
        st.write("**Distance covered along the route**")
        st.line_chart(tt.set_index("Stop")["Km"])

    # ======================================================================================
    # TAB 4 - Insights
    # ======================================================================================
    with tab4:
        k = st.columns(4)
        k[0].metric("Schedule rows", f"{len(df):,}")
        k[1].metric("Longest journey", fmt_dur(trains.Duration_Min.max()))
        k[2].metric("Most stops", int(trains.Stops.max()))
        k[3].metric("Median speed", f"{trains.Speed_kmph.median():.0f} km/h")
        l, r = st.columns(2)
        l.write("**Top 15 busiest stations (trains)**")
        l.bar_chart(stations.head(15).set_index("Name")["Trains"])
        r.write("**Trains by route type**")
        r.bar_chart(trains.Route_Type.value_counts().reindex(["Short", "Medium", "Long"]))
        l, r = st.columns(2)
        l.write("**Average journey time (hours) by route type**")
        l.bar_chart(trains.groupby("Route_Type").Duration_H.mean().reindex(["Short", "Medium", "Long"]))
        r.write("**Median speed (km/h) by route type**")
        r.bar_chart(trains[trains.Speed_kmph <= 130].groupby("Route_Type").Speed_kmph.median().reindex(["Short", "Medium", "Long"]))
        st.write("**Longest-running trains**")
        st.dataframe(trains.nlargest(10, "Duration_Min")[["Train_No", "Start", "End", "Distance_km", "Duration_H", "Stops"]], hide_index=True)


if __name__ == "__main__":
    if st is not None:
        main()
