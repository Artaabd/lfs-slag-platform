import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Polygon

# تضمین شناسایی ماژول‌های پوشه src در هر مسیر اجرا
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_xrf_20_heats.csv"

for p in (str(CURRENT_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.agent import LadleSlagDecisionAgent
except ImportError:
    from agent import LadleSlagDecisionAgent


# ==========================================
# تنظیمات صفحه و استایل راست‌به‌چپ (RTL) کامل
# ==========================================
st.set_page_config(
    page_title="سامانه تصمیم‌یار هوشمند سرباره کوره پاتیل (LFS)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* راست‌چین کردن ساختار اصلی صفحه، سایدبار و متون */
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"] {
            direction: rtl !important;
            text-align: right !important;
            font-family: "Vazirmatn", "IRANSans", "Segoe UI", Tahoma, sans-serif;
        }

        /* تیترها، پاراگراف‌ها، لیبل‌ها، هشدارها و Expanderها */
        h1, h2, h3, h4, h5, h6,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"],
        [data-testid="stCaptionContainer"],
        [data-testid="stAlert"],
        [data-testid="stExpander"],
        [data-testid="stExpander"] summary {
            direction: rtl !important;
            text-align: right !important;
        }

        /* اصلاح فاصله و جایگاه بولت‌های لیست در حالت راست‌چین */
        [data-testid="stMarkdownContainer"] ul,
        [data-testid="stMarkdownContainer"] ol {
            padding-right: 1.5rem !important;
            padding-left: 0 !important;
            margin-right: 0.25rem !important;
        }
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li {
            line-height: 1.8;
        }

        /* تب‌ها و چیدمان راست‌به‌چپ آن‌ها */
        .stTabs [data-baseweb="tab-list"] {
            direction: rtl !important;
            justify-content: flex-start !important;
            gap: 8px;
        }

        /* کارت‌های KPI: تیتر راست‌چین، عدد و علامت منفی و واحد بدون برعکس شدن */
        [data-testid="stMetric"] {
            direction: rtl !important;
            text-align: right !important;
        }
        [data-testid="stMetricLabel"] {
            justify-content: flex-start !important;
            text-align: right !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            direction: ltr !important;
            unicode-bidi: isolate !important;
            text-align: right !important;
            justify-content: flex-end !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }
        [data-testid="stMetricDelta"],
        [data-testid="stMetricDelta"] * {
            direction: ltr !important;
            unicode-bidi: isolate !important;
        }

        /* چت و ورودی پیام */
        [data-testid="stChatMessage"],
        [data-testid="stChatMessageContent"],
        [data-testid="stChatInput"] textarea {
            direction: rtl !important;
            text-align: right !important;
        }

        /* اصلاح کامل اسلایدرها در همه تب‌ها: ریل و اعداد کمینه/بیشینه چپ‌به‌راست، تیتر راست‌چین */
        [data-testid="stSlider"] > div,
        [data-testid="stSliderTickBar"],
        [data-baseweb="slider"],
        [data-testid="stCodeBlock"],
        [data-testid="stJson"] {
            direction: ltr !important;
            text-align: left !important;
        }
        [data-testid="stSlider"] [data-testid="stWidgetLabel"],
        [data-testid="stSlider"] [data-testid="stWidgetLabel"] * {
            direction: rtl !important;
            text-align: right !important;
        }
        /* حذف دکمه جمع‌شدن سایدبار برای ثابت ماندن پنل ورودی‌ها */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
    /* رفع بریدگی و نصفه‌نمایش‌دادن عکس‌ها و نمودارها در حالت RTL */
[data-testid="stImage"],
[data-testid="stImageContainer"],
[data-testid="stFullScreenFrame"],
[data-testid="stPyplot"],
.stPlotlyChart {
    direction: ltr !important;
    text-align: center !important;
    overflow: visible !important;
}

[data-testid="stImage"] img,
[data-testid="stImageContainer"] img,
[data-testid="stFullScreenFrame"] img {
    max-width: 100% !important;
    height: auto !important;
    display: block !important;
    margin: 0 auto !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# ساخت و بارگذاری فایل نمونه ۲۰ ذوبه واقعی (XRF)
# ==========================================
def build_sample_20_heats_df() -> pd.DataFrame:
    """ایجاد دیتاست نمونه ۲۰ ذوبه صنعتی شامل ذوب‌های نرمال، پرفلوراید، پرریسک پودرشوندگی، ویسکوز و ۲ ذوب مرزی/OOD."""
    rows = [
        # ۸ ذوب نرمال / استاندارد کوره پاتیل
        {"Heat_ID": "H-101", "CaO": 52.0, "Al2O3": 18.0, "SiO2": 14.0, "MgO": 8.0, "CaF2": 2.0, "FeO": 1.2, "MnO": 0.4, "Temperature_C": 1600, "Initial_S_ppm": 240, "Note": "استاندارد پاتیل"},
        {"Heat_ID": "H-102", "CaO": 53.5, "Al2O3": 20.5, "SiO2": 13.0, "MgO": 7.5, "CaF2": 1.2, "FeO": 1.0, "MnO": 0.3, "Temperature_C": 1610, "Initial_S_ppm": 260, "Note": "کم‌فلوراید / مناسب بتن سبز"},
        {"Heat_ID": "H-103", "CaO": 50.0, "Al2O3": 22.0, "SiO2": 16.5, "MgO": 7.0, "CaF2": 1.0, "FeO": 1.4, "MnO": 0.5, "Temperature_C": 1595, "Initial_S_ppm": 220, "Note": "پتانسیل بالای بتن خودترمیم‌شونده"},
        {"Heat_ID": "H-104", "CaO": 54.0, "Al2O3": 24.0, "SiO2": 10.0, "MgO": 7.0, "CaF2": 2.5, "FeO": 0.8, "MnO": 0.3, "Temperature_C": 1615, "Initial_S_ppm": 300, "Note": "آلومیناتی گوگردزدای قوی"},
        {"Heat_ID": "H-105", "CaO": 48.5, "Al2O3": 19.0, "SiO2": 20.5, "MgO": 8.0, "CaF2": 1.0, "FeO": 1.5, "MnO": 0.5, "Temperature_C": 1600, "Initial_S_ppm": 250, "Note": "نزدیک استوکیومتری C2S + آلومینات"},
        {"Heat_ID": "H-106", "CaO": 51.0, "Al2O3": 17.0, "SiO2": 18.0, "MgO": 8.5, "CaF2": 1.5, "FeO": 1.8, "MnO": 0.6, "Temperature_C": 1590, "Initial_S_ppm": 230, "Note": "استاندارد شیفت شب"},
        {"Heat_ID": "H-107", "CaO": 49.0, "Al2O3": 21.0, "SiO2": 19.0, "MgO": 7.0, "CaF2": 0.8, "FeO": 1.1, "MnO": 0.4, "Temperature_C": 1605, "Initial_S_ppm": 210, "Note": "فلوراید بسیار کم / بتن سبز"},
        {"Heat_ID": "H-108", "CaO": 52.5, "Al2O3": 19.5, "SiO2": 15.0, "MgO": 7.5, "CaF2": 2.2, "FeO": 1.3, "MnO": 0.5, "Temperature_C": 1600, "Initial_S_ppm": 275, "Note": "ذوب متعادل"},
        # ۴ ذوب پرفلوراید (ریسک شستشوی فلوراید بالا)
        {"Heat_ID": "H-109", "CaO": 51.0, "Al2O3": 16.0, "SiO2": 14.0, "MgO": 7.5, "CaF2": 6.5, "FeO": 1.5, "MnO": 0.5, "Temperature_C": 1590, "Initial_S_ppm": 290, "Note": "پرفلوراید (مصرف بالای CaF2)"},
        {"Heat_ID": "H-110", "CaO": 53.0, "Al2O3": 15.0, "SiO2": 13.5, "MgO": 8.0, "CaF2": 5.8, "FeO": 1.2, "MnO": 0.4, "Temperature_C": 1600, "Initial_S_ppm": 265, "Note": "پرفلوراید / هشدار زیست‌محیطی"},
        {"Heat_ID": "H-111", "CaO": 49.5, "Al2O3": 18.0, "SiO2": 15.0, "MgO": 7.0, "CaF2": 7.2, "FeO": 1.6, "MnO": 0.5, "Temperature_C": 1585, "Initial_S_ppm": 280, "Note": "پرفلوراید شدید"},
        {"Heat_ID": "H-112", "CaO": 50.5, "Al2O3": 17.5, "SiO2": 16.0, "MgO": 8.0, "CaF2": 4.8, "FeO": 1.4, "MnO": 0.4, "Temperature_C": 1595, "Initial_S_ppm": 245, "Note": "پرفلوراید مرزی"},
        # ۴ ذوب بازیسیته بالا / پرریسک پودرشوندگی C2S
        {"Heat_ID": "H-113", "CaO": 57.5, "Al2O3": 7.0, "SiO2": 26.5, "MgO": 5.5, "CaF2": 1.0, "FeO": 1.4, "MnO": 0.4, "Temperature_C": 1605, "Initial_S_ppm": 250, "Note": "پرریسک پودرشوندگی γ-C2S"},
        {"Heat_ID": "H-114", "CaO": 59.0, "Al2O3": 8.5, "SiO2": 24.0, "MgO": 5.0, "CaF2": 1.2, "FeO": 1.2, "MnO": 0.3, "Temperature_C": 1610, "Initial_S_ppm": 270, "Note": "بازیسیته و آهک آزاد بالا"},
        {"Heat_ID": "H-115", "CaO": 56.0, "Al2O3": 10.0, "SiO2": 25.0, "MgO": 6.0, "CaF2": 1.5, "FeO": 1.0, "MnO": 0.5, "Temperature_C": 1600, "Initial_S_ppm": 235, "Note": "نزدیک پنجره C2S با Al2O3 کم"},
        {"Heat_ID": "H-116", "CaO": 60.0, "Al2O3": 11.0, "SiO2": 18.0, "MgO": 6.5, "CaF2": 2.0, "FeO": 1.5, "MnO": 0.4, "Temperature_C": 1620, "Initial_S_ppm": 260, "Note": "بازیسیته بسیار بالا (B2>3.3)"},
        # ۲ ذوب ویسکوز / سیلیسی نیازمند اصلاح اقتصادی
        {"Heat_ID": "H-117", "CaO": 40.5, "Al2O3": 18.0, "SiO2": 29.5, "MgO": 7.0, "CaF2": 1.0, "FeO": 2.8, "MnO": 0.8, "Temperature_C": 1575, "Initial_S_ppm": 295, "Note": "ویسکوز و کم‌باز (نیازمند آهک)"},
        {"Heat_ID": "H-118", "CaO": 42.0, "Al2O3": 16.5, "SiO2": 27.5, "MgO": 7.5, "CaF2": 1.2, "FeO": 3.5, "MnO": 1.0, "Temperature_C": 1580, "Initial_S_ppm": 310, "Note": "سیلیسی و اکسیدی"},
        # ۲ ذوب مرزی / خروج از دامنه آموزش (OOD)
        {"Heat_ID": "H-119", "CaO": 41.0, "Al2O3": 14.0, "SiO2": 16.0, "MgO": 21.5, "CaF2": 4.5, "FeO": 2.0, "MnO": 0.5, "Temperature_C": 1360, "Initial_S_ppm": 260, "Note": "ذوب OOD (MgO و دمای غیرعادی)"},
        {"Heat_ID": "H-120", "CaO": 36.0, "Al2O3": 42.0, "SiO2": 8.0, "MgO": 6.0, "CaF2": 5.5, "FeO": 1.8, "MnO": 0.5, "Temperature_C": 1735, "Initial_S_ppm": 240, "Note": "ذوب مرزی/OOD (آلومینا و دمای بسیار بالا)"},
    ]
    return pd.DataFrame(rows)


def ensure_sample_csv_exists() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not SAMPLE_CSV_PATH.exists():
        df_sample = build_sample_20_heats_df()
        df_sample.to_csv(SAMPLE_CSV_PATH, index=False, encoding="utf-8-sig")
        return df_sample
    return pd.read_csv(SAMPLE_CSV_PATH)


# ==========================================
# نمونه‌های آماده صنعتی برای تست سریع تک‌ذوبی
# ==========================================
INDUSTRIAL_PRESETS = {
    "سرباره استاندارد کوره پاتیل (پیش‌فرض)": {
        "CaO": 52.0, "Al2O3": 18.0, "SiO2": 14.0, "MgO": 8.0,
        "CaF2": 3.0, "FeO": 1.5, "MnO": 0.5, "T": 1600,
    },
    "سرباره گوگردزدای قوی (آلومیناتی کم‌اکسید)": {
        "CaO": 55.0, "Al2O3": 26.0, "SiO2": 8.0, "MgO": 7.0,
        "CaF2": 3.0, "FeO": 0.5, "MnO": 0.5, "T": 1610,
    },
    "سرباره ویسکوز و کم‌باز (نیازمند اصلاح اقتصادی)": {
        "CaO": 40.0, "Al2O3": 18.0, "SiO2": 30.0, "MgO": 7.0,
        "CaF2": 1.0, "FeO": 3.0, "MnO": 1.0, "T": 1570,
    },
    "سرباره اکسیدی مشکل‌دار (FeO و MnO بالا)": {
        "CaO": 46.0, "Al2O3": 16.0, "SiO2": 16.0, "MgO": 7.0,
        "CaF2": 2.0, "FeO": 9.0, "MnO": 4.0, "T": 1590,
    },
    "سرباره پرریسک پودرشوندگی (C2S بالا)": {
        "CaO": 58.0, "Al2O3": 6.0, "SiO2": 28.0, "MgO": 5.0,
        "CaF2": 1.0, "FeO": 1.5, "MnO": 0.5, "T": 1600,
    },
    "نمونه تست خروج از دامنه (OOD - MgO و دمای غیرعادی)": {
        "CaO": 42.0, "Al2O3": 14.0, "SiO2": 15.0, "MgO": 22.0,
        "CaF2": 5.0, "FeO": 1.5, "MnO": 0.5, "T": 1350,
    },
}

DEFAULT_PRESET_NAME = list(INDUSTRIAL_PRESETS.keys())[0]
if "inp_cao" not in st.session_state:
    d0 = INDUSTRIAL_PRESETS[DEFAULT_PRESET_NAME]
    st.session_state["inp_cao"] = float(d0["CaO"])
    st.session_state["inp_al2o3"] = float(d0["Al2O3"])
    st.session_state["inp_sio2"] = float(d0["SiO2"])
    st.session_state["inp_mgo"] = float(d0["MgO"])
    st.session_state["inp_caf2"] = float(d0["CaF2"])
    st.session_state["inp_feo"] = float(d0["FeO"])
    st.session_state["inp_mno"] = float(d0["MnO"])
    st.session_state["inp_temp"] = int(d0["T"])


def apply_selected_preset() -> None:
    name = st.session_state.get("selected_preset", DEFAULT_PRESET_NAME)
    p = INDUSTRIAL_PRESETS[name]
    st.session_state["inp_cao"] = float(p["CaO"])
    st.session_state["inp_al2o3"] = float(p["Al2O3"])
    st.session_state["inp_sio2"] = float(p["SiO2"])
    st.session_state["inp_mgo"] = float(p["MgO"])
    st.session_state["inp_caf2"] = float(p["CaF2"])
    st.session_state["inp_feo"] = float(p["FeO"])
    st.session_state["inp_mno"] = float(p["MnO"])
    st.session_state["inp_temp"] = int(p["T"])


# ==========================================
# بارگذاری کش‌شده ایجنت
# ==========================================
@st.cache_resource
def load_agent(model_name: str) -> LadleSlagDecisionAgent:
    return LadleSlagDecisionAgent(model_name=model_name)


# ==========================================
# تابع رسم نمودار شبه‌سه‌تایی CaO - SiO2 - Al2O3
# ==========================================
def _ternary_xy(cao: float, sio2: float, al2o3: float) -> tuple[float, float]:
    total = max(cao + sio2 + al2o3, 1e-9)
    c = cao / total
    a = al2o3 / total
    x = c + 0.5 * a
    y = (np.sqrt(3.0) / 2.0) * a
    return float(x), float(y)


def plot_pseudo_ternary(
    cao: float,
    sio2: float,
    al2o3: float,
    target_point: tuple[float, float, float] | None = None,
    target_label: str = "Optimized Slag",
):
    """رسم نمودار شبه‌سه‌تایی CaO-SiO2-Al2O3 با نواحی کلیدی تصفیه و ریسک پودرشوندگی."""
    h = np.sqrt(3.0) / 2.0
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=130)

    tri = Polygon(
        [[0, 0], [1, 0], [0.5, h]],
        closed=True,
        facecolor="#f8fafc",
        edgecolor="#334155",
        linewidth=1.6,
    )
    ax.add_patch(tri)

    for frac in (0.2, 0.4, 0.6, 0.8):
        p1 = _ternary_xy(1 - frac, 0, frac)
        p2 = _ternary_xy(0, 1 - frac, frac)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#cbd5e1", linestyle="--", linewidth=0.7, zorder=1)

        p1 = _ternary_xy(frac, 1 - frac, 0)
        p2 = _ternary_xy(frac, 0, 1 - frac)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#cbd5e1", linestyle="--", linewidth=0.7, zorder=1)

        p1 = _ternary_xy(1 - frac, frac, 0)
        p2 = _ternary_xy(0, frac, 1 - frac)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#cbd5e1", linestyle="--", linewidth=0.7, zorder=1)

    opt_pts = [
        _ternary_xy(64, 6, 30),
        _ternary_xy(64, 20, 16),
        _ternary_xy(50, 22, 28),
        _ternary_xy(48, 8, 44),
        _ternary_xy(55, 5, 40),
    ]
    ax.add_patch(
        Polygon(
            opt_pts,
            closed=True,
            facecolor="#22c55e",
            alpha=0.22,
            edgecolor="#15803d",
            linewidth=1.2,
            label="Optimal LFS Refining Window",
            zorder=2,
        )
    )

    dust_pts = [
        _ternary_xy(72, 28, 0),
        _ternary_xy(58, 42, 0),
        _ternary_xy(54, 34, 12),
        _ternary_xy(66, 22, 12),
    ]
    ax.add_patch(
        Polygon(
            dust_pts,
            closed=True,
            facecolor="#ef4444",
            alpha=0.20,
            edgecolor="#b91c1c",
            linewidth=1.2,
            linestyle="--",
            label="High γ-C2S Dusting Risk Zone",
            zorder=2,
        )
    )

    cx, cy = _ternary_xy(cao, sio2, al2o3)
    tot = max(cao + sio2 + al2o3, 1e-9)
    ax.scatter(
        [cx],
        [cy],
        s=115,
        color="#2563eb",
        edgecolor="white",
        linewidth=1.5,
        zorder=5,
        label=f"Base Slag ({cao/tot*100:.0f}C / {sio2/tot*100:.0f}S / {al2o3/tot*100:.0f}A)",
    )

    if target_point is not None:
        tx, ty = _ternary_xy(*target_point)
        ax.scatter(
            [tx],
            [ty],
            s=115,
            marker="^",
            color="#d97706",
            edgecolor="white",
            linewidth=1.3,
            zorder=6,
            label=target_label,
        )
        if np.hypot(tx - cx, ty - cy) > 0.008:
            ax.annotate(
                "",
                xy=(tx, ty),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color="#d97706", lw=2.0),
                zorder=5,
            )

    ax.text(0.5, h + 0.035, "Al2O3 (100%)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0f172a")
    ax.text(-0.02, -0.04, "SiO2 (100%)", ha="left", va="top", fontsize=10, fontweight="bold", color="#0f172a")
    ax.text(1.02, -0.04, "CaO (100%)", ha="right", va="top", fontsize=10, fontweight="bold", color="#0f172a")

    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.10, h + 0.10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=1, fontsize=8.5, frameon=True)
    plt.tight_layout()
    return fig


# ==========================================
# تابع امتیازدهی و اولویت‌بندی صنایع بازیافت
# ==========================================
def score_industrial_reuse(eval_data: dict) -> list[dict]:
    """محاسبه امتیاز تناسب (0 تا 100) برای 4 مسیر اصلی بازیافت سرباره کوره پاتیل."""
    wp = eval_data.get("weight_percent", {})
    cao = float(wp.get("CaO", 0.0))
    al2o3 = float(wp.get("Al2O3", 0.0))
    sio2 = float(wp.get("SiO2", 0.0))
    mgo = float(wp.get("MgO", 0.0))
    caf2 = float(wp.get("CaF2", 0.0))
    feo_mno = float(eval_data.get("FeO_plus_MnO", 0.0))
    log_cs = float(eval_data.get("estimated_log_Cs", -3.0))
    b2 = float(eval_data.get("basicity_CaO_SiO2", 1.0))
    vis = float(eval_data.get("predicted_viscosity_Pas", 0.5))
    dusting = str(eval_data.get("dusting_risk_level", "متوسط")).split("(")[0].strip()

    def clamp(val: float) -> int:
        return int(max(10, min(98, round(val))))

    def status_label(score: int) -> str:
        if score >= 75:
            return "بسیار مناسب"
        if score >= 55:
            return "مناسب (با پیش‌فرآوری)"
        return "نامناسب / محدود"

    s_steel = 55.0
    if 45 <= cao <= 62:
        s_steel += 18
    elif cao >= 38:
        s_steel += 8
    if 12 <= al2o3 <= 30:
        s_steel += 12
    if feo_mno <= 2.5:
        s_steel += 12
    elif feo_mno > 5.0:
        s_steel -= 18
    if log_cs >= -2.3:
        s_steel += 6
    if vis > 0.6:
        s_steel -= 8
    s_steel = clamp(s_steel)

    s_cement = 62.0
    if (cao + sio2 + al2o3) >= 78:
        s_cement += 14
    if mgo <= 8.0:
        s_cement += 10
    elif mgo > 12.0:
        s_cement -= 20
    if caf2 <= 1.5:
        s_cement += 8
    elif caf2 > 4.0:
        s_cement -= 18
    if feo_mno > 4.0:
        s_cement -= 10
    if "بالا" in dusting:
        s_cement -= 6
    s_cement = clamp(s_cement)

    s_road = 60.0
    if cao >= 40:
        s_road += 12
    if caf2 <= 2.0:
        s_road += 10
    elif caf2 > 4.0:
        s_road -= 22
    if "بالا" in dusting:
        s_road -= 14
    elif "کم" in dusting:
        s_road += 10
    if mgo > 12.0:
        s_road -= 10
    s_road = clamp(s_road)

    s_ceramic = 45.0
    if (sio2 + al2o3) >= 45:
        s_ceramic += 28
    elif (sio2 + al2o3) >= 35:
        s_ceramic += 14
    else:
        s_ceramic -= 12
    if 1.0 <= b2 <= 2.2:
        s_ceramic += 14
    elif b2 > 3.2:
        s_ceramic -= 14
    if feo_mno <= 2.0:
        s_ceramic += 8
    s_ceramic = clamp(s_ceramic)

    routes = [
        {
            "title": "بازگشت به چرخه فولادسازی (EAF / LF)",
            "score": s_steel,
            "status": status_label(s_steel),
            "reason": f"CaO={cao:.1f}%، Al2O3={al2o3:.1f}% و FeO+MnO={feo_mno:.2f}% (پتانسیل جایگزینی آهک و سرباره‌ساز).",
            "action": "بررسی گوگرد کل سرباره و بریکت‌سازی یا تزریق کنترل‌شده به کوره قوس الکتریکی یا پاتیل.",
        },
        {
            "title": "بتن سبز و خودترمیم‌شونده / مکمل سیمانی (SCM)",
            "score": s_cement,
            "status": status_label(s_cement),
            "reason": f"مجموع فازهای سیمانی (CaO+SiO2+Al2O3) برابر {cao + sio2 + al2o3:.1f}% و MgO={mgo:.1f}%.",
            "action": "آزمون انبساط حجمی (آهک آزاد/اتوکلاو)، کنترل نرخ سرد شدن/فاز آمورف و پایش CaF2 برای زمان گیرش.",
        },
        {
            "title": "راه‌سازی، زیرسازی و تثبیت خاک",
            "score": s_road,
            "status": status_label(s_road),
            "reason": f"ریسک پودرشوندگی «{dusting}» و CaF2={caf2:.1f}% (اثر مستقیم بر دانه‌بندی و ملاحظات زیست‌محیطی).",
            "action": "هوادهی (Aging) برای پایدارسازی آهک آزاد و آزمون شستشوی فلوراید (TCLP) در صورت حضور CaF2.",
        },
        {
            "title": "پشم‌سنگ، سرامیک و شیشه‌سرامیک",
            "score": s_ceramic,
            "status": status_label(s_ceramic),
            "reason": f"نسبت بازیسیته B2={b2:.2f} و مجموع شبکه‌سازها (SiO2+Al2O3) برابر {sio2 + al2o3:.1f}%.",
            "action": "در بازیسیته بالا نیاز به اختلاط با سیلیس یا خاکستر بادی برای تنظیم نقطه ذوب و شیشه‌ای‌شدن دارد.",
        },
    ]
    return sorted(routes, key=lambda x: x["score"], reverse=True)


def build_technical_report(eval_data: dict, reuse_routes: list[dict]) -> str:
    """ساخت متن گزارش فنی قابل دانلود برای نمونه فعلی."""
    dust_clean = str(eval_data.get("dusting_risk_level", "نامشخص")).split("(")[0].strip()
    ci_low = eval_data.get("viscosity_ci_low_Pas")
    ci_high = eval_data.get("viscosity_ci_high_Pas")
    ci_str = f"[{ci_low:.4f}, {ci_high:.4f}] Pa.s" if ci_low is not None and ci_high is not None else "ناموجود"

    ds = eval_data.get("desulfurization", {})
    gc = eval_data.get("green_concrete_screening", {})
    fr = eval_data.get("furnace_recycling", {})
    er = eval_data.get("einstein_roscoe", {})

    lines = [
        "# گزارش فنی سامانه تصمیم‌یار سرباره کوره پاتیل (LFS)",
        "",
        "## ۱. ترکیب شیمیایی نرمال‌شده (wt% = 100%)",
    ]
    for ox, val in eval_data.get("weight_percent", {}).items():
        lines.append(f"- {ox}: {float(val):.2f}%")

    lines.extend(
        [
            "",
            "## ۲. شاخص‌های ترمودینامیکی، ویسکوزیته و عدم قطعیت",
            f"- دمای فرآیند: {eval_data['temperature_C']} °C ({eval_data['temperature_K']} K)",
            f"- ویسکوزیته فاز مذاب ({eval_data['model_used']}): {eval_data['predicted_viscosity_Pas']:.4f} Pa.s | بازه اطمینان ۹۰٪: {ci_str}",
            f"- تحلیل حساسیت کسر جامد (Einstein-Roscoe، fs={er.get('solid_fraction_fs', 0)}): ویسکوزیته مؤثر = {er.get('eta_eff_Pas', eval_data['predicted_viscosity_Pas'])} Pa.s",
            f"- مدل‌های کلاسیک مرجع: Urbain (1987) = {eval_data.get('urbain_viscosity_Pas')} Pa.s | Riboud (1981) = {eval_data.get('riboud_viscosity_Pas')} Pa.s",
            f"- بازیسیته نوری استاندارد: {eval_data['optical_basicity']:.4f} | تصحیح‌شده Mills: {eval_data['optical_basicity_corrected']:.4f}",
            f"- ظرفیت گوگردزدایی (log Cs): {eval_data['estimated_log_Cs']:.3f} | Ls: {ds.get('Ls')} | گوگرد نهایی: {ds.get('final_s_ppm')} ppm | گوگرد حذف‌شده: {ds.get('removed_s_kg')} kg ({ds.get('desulfurization_pct')}%)",
            f"- شاخص‌ها: B2 = {eval_data['basicity_CaO_SiO2']:.2f} | B3 = {eval_data['basicity_B3']:.2f} | مانسمان = {eval_data['mannesmann_index']:.3f}",
            f"- ریسک پودرشوندگی (C2S): {dust_clean} | وضعیت دامنه مدل: {'درون دامنه معتبر' if eval_data.get('in_domain') else 'خارج از دامنه (OOD)'}",
            "",
            "## ۳. غربالگری بتن سبز و خودترمیم‌شونده",
            f"- مدول هیدرولیکی ({gc.get('hydraulic_modulus_formula')}): {gc.get('hydraulic_modulus')} ({gc.get('hydraulic_modulus_status')})",
            f"- شاخص پتانسیل خودترمیم‌شوندگی: {gc.get('self_healing_score')}% ({gc.get('self_healing_level')})",
            f"- ریسک شستشوی فلوراید: {gc.get('fluoride_leaching_risk')} — {gc.get('fluoride_warning')}",
            f"- قید فنی: {gc.get('chemistry_only_disclaimer')}",
            "",
            "## ۴. ارزیاب چندکوره‌ای بازگشت سرباره به کوره (Multi-Furnace Router)",
            f"- بهترین کوره مقصد: {fr.get('target_furnace', 'نامشخص')} ({fr.get('primary_status', '')}) | سقف مصرف: {fr.get('dosage_limit', '')}",
            f"- وضعیت گوگرد سرباره: {fr.get('sulfur_note', '')}",
            f"- الزام آماده‌سازی فیزیکی: {fr.get('handling_requirement', '')}",
            f"- افزودنی‌های تکمیلی: {fr.get('required_additives_short', '')}",
            f"- هشدار کلیدی: {fr.get('key_warning', '')}",
            "",
            "## ۵. اولویت‌بندی صنایع بازیافت",
        ]
    )
    for r in reuse_routes:
        lines.append(f"- **{r['title']}** | امتیاز: {r['score']}% ({r['status']})")
        lines.append(f"  - دلیل فنی: {r['reason']}")
        lines.append(f"  - پیش‌نیاز اجرایی: {r['action']}")

    return "\n".join(lines)


# ==========================================
# پنل کناری (نمونه‌های آماده، ترکیب شیمیایی، دما، گوگرد اختیاری و تنظیمات LLM)
# ==========================================
with st.sidebar:
    st.header("انتخاب سریع نمونه صنعتی")
    st.selectbox(
        "بارگذاری سناریوی آماده:",
        options=list(INDUSTRIAL_PRESETS.keys()),
        key="selected_preset",
        on_change=apply_selected_preset,
    )

    st.markdown("---")
    st.header("آنالیز شیمیایی و دمای سرباره")
    st.caption("درصد وزنی اکسیدها (wt%) مطابق آنالیز XRF را وارد کنید:")

    cao = st.number_input("CaO (%)", min_value=0.0, max_value=100.0, step=0.5, key="inp_cao")
    al2o3 = st.number_input("Al2O3 (%)", min_value=0.0, max_value=100.0, step=0.5, key="inp_al2o3")
    sio2 = st.number_input("SiO2 (%)", min_value=0.0, max_value=100.0, step=0.5, key="inp_sio2")
    mgo = st.number_input("MgO (%)", min_value=0.0, max_value=100.0, step=0.5, key="inp_mgo")
    caf2 = st.number_input("CaF2 (%)", min_value=0.0, max_value=100.0, step=0.5, key="inp_caf2")
    feo = st.number_input("FeO (%)", min_value=0.0, max_value=100.0, step=0.25, key="inp_feo")
    mno = st.number_input("MnO (%)", min_value=0.0, max_value=100.0, step=0.25, key="inp_mno")

    temperature = st.slider(
        "دمای فرآیند (°C)",
        min_value=1300,
        max_value=1750,
        step=10,
        key="inp_temp",
    )

    use_slag_s = st.checkbox(
        "ثبت اختیاری گوگرد کل سرباره (S%)",
        value=False,
        key="chk_slag_s",
        help="در صورت نداشتن آنالیز گوگرد سرباره، تیک را خالی بگذارید تا شرط گوگرد به‌صورت قید آزمایشگاهی گزارش شود.",
    )
    if use_slag_s:
        slag_sulfur_wt = float(
            st.number_input(
                "گوگرد کل سرباره S (wt%)",
                min_value=0.0,
                max_value=5.0,
                value=0.45,
                step=0.05,
                format="%.2f",
                key="inp_slag_s",
            )
        )
    else:
        slag_sulfur_wt = None

    total_input = cao + al2o3 + sio2 + mgo + caf2 + feo + mno
    if total_input <= 0:
        st.error("مجموع درصد اکسیدها نمی‌تواند صفر باشد.")
        st.stop()

    st.info(f"مجموع ورودی: {total_input:.1f}% (به‌صورت خودکار به ۱۰۰٪ نرمال‌سازی می‌شود)")

    st.markdown("---")
    st.subheader("تنظیمات هوش مصنوعی")
    selected_llm = "local-expert"

# ==========================================
# اجرای موتور محاسباتی و آماده‌سازی ایجنت
# ==========================================
agent = load_agent(selected_llm)
status = agent.get_status()

base_comp = {
    "CaO": cao,
    "Al2O3": al2o3,
    "SiO2": sio2,
    "MgO": mgo,
    "CaF2": caf2,
    "FeO": feo,
    "MnO": mno,
}

# مقادیر پیش‌فرض پارامترهای ΔS و کسر جامد (قابل تغییر در تب ۱)
ds_a_o = float(st.session_state.get("ds_a_o", 0.0005))
ds_slag_ratio = float(st.session_state.get("ds_slag_ratio", 15.0))
ds_init_s = float(st.session_state.get("ds_init_s", 250.0))
ds_melt_ton = float(st.session_state.get("ds_melt_ton", 100.0))
er_fs = float(st.session_state.get("er_fs_slider", 0.0))

eval_data = agent.engine.evaluate_slag(
    **base_comp,
    temperature=float(temperature),
    a_O=ds_a_o,
    slag_ratio_kg_per_ton=ds_slag_ratio,
    initial_s_ppm=ds_init_s,
    melt_weight_ton=ds_melt_ton,
    solid_fraction_fs=er_fs,
    slag_sulfur_wt=slag_sulfur_wt,
)


# ==========================================
# هدر و کارت‌های شاخص کلیدی (KPIs)
# ==========================================
st.title("سامانه تصمیم‌یار هوشمند مدیریت و بازیافت سرباره کوره پاتیل (LFS)")

ml_r2 = status.get("ml_test_r2")
r2_text = f"{ml_r2:.4f}" if isinstance(ml_r2, (int, float)) else "N/A"

st.caption(
    f"مدل پیش‌بینی ویسکوزیته: **{status.get('ml_model')}** | "
    f"دقت تست ($R^2$): **{r2_text}** | "
    f"موتور تحلیل: **موتور خبره محلی + RAG** | "
    f"پایگاه دانش RAG: **{status.get('rag_docs', 0)} سند**"
)

if eval_data.get("ood_warnings"):
    warn_lines = "\n".join(f"- {w}" for w in eval_data["ood_warnings"])
    st.warning(f"**هشدار خروج از دامنه آموزش مدل (OOD - برون‌یابی):**\n{warn_lines}")

log_cs_val = eval_data["estimated_log_Cs"]
cs_label = "مطلوب" if log_cs_val >= -2.2 else ("متوسط" if log_cs_val >= -2.7 else "ضعیف")
dust_clean = str(eval_data.get("dusting_risk_level", "نامشخص")).split("(")[0].strip()

ci_low = eval_data.get("viscosity_ci_low_Pas")
ci_high = eval_data.get("viscosity_ci_high_Pas")
vis_delta_str = (
    f"90% CI: [{ci_low:.3f}, {ci_high:.3f}]"
    if ci_low is not None and ci_high is not None
    else f"{eval_data['predicted_viscosity_Poise']:.2f} Poise"
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric(
        "ویسکوزیته مذاب پیش‌بینی‌شده",
        f"{eval_data['predicted_viscosity_Pas']:.4f} Pa.s",
        vis_delta_str,
    )
with k2:
    st.metric(
        "بازیسیته نوری (OB)",
        f"{eval_data['optical_basicity']:.4f}",
        f"Mills: {eval_data['optical_basicity_corrected']:.4f}",
    )
with k3:
    st.metric(
        "ظرفیت گوگردزدایی (log Cs)",
        f"{log_cs_val:.3f}",
        f"{cs_label} | ΔS: {eval_data['desulfurization']['desulfurization_pct']:.1f}%",
    )
with k4:
    st.metric(
        "شاخص مانسمان",
        f"{eval_data['mannesmann_index']:.3f}",
        f"B2: {eval_data['basicity_CaO_SiO2']:.2f} | B3: {eval_data['basicity_B3']:.2f}",
    )
with k5:
    st.metric(
        "ریسک پودرشوندگی (C2S)",
        dust_clean,
        f"فلوراید: {eval_data['green_concrete_screening']['fluoride_leaching_risk']}",
    )

st.markdown("---")


# ==========================================
# تب‌های اصلی داشبورد (۶ تب)
# ==========================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "تحلیل متالورژیکی و بازیافت",
        "شبیه‌ساز افزودنی و موازنه جرم",
        "بهینه‌سازی معکوس (شارژ اقتصادی)",
        "تحلیل دسته‌ای XRF (کل شیفت)",
        "مشاوره با AI Agent",
        "مستندات، GroupKFold و SHAP",
    ]
)


# ------------------------------------------
# تب ۱: تحلیل متالورژیکی + ΔS + بتن سبز + ارزیاب چندکوره‌ای + Einstein-Roscoe + نمودار سه‌تایی + ماتریس صنایع
# ------------------------------------------
with tab1:
    wp_norm = eval_data.get("weight_percent", {})

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.subheader("ارزیابی عملکرد تصفیه در کوره پاتیل")
        with st.container(border=True):
            for item in eval_data.get("refining_assessment", []):
                st.markdown(f"- {item}")

        st.subheader("مقایسه پیش‌بینی ویسکوزیته (یادگیری ماشین در برابر مدل‌های کلاسیک)")
        bench_df = pd.DataFrame(
            [
                {
                    "روش محاسبه": f"یادگیری ماشین ({eval_data['model_used']})",
                    "ویسکوزیته (Pa.s)": round(float(eval_data["predicted_viscosity_Pas"]), 4),
                    "بازه اطمینان ۹۰٪ (Pa.s)": (
                        f"[{ci_low:.4f}, {ci_high:.4f}]"
                        if ci_low is not None and ci_high is not None
                        else "ناموجود"
                    ),
                },
                {
                    "روش محاسبه": "مدل کلاسیک Urbain (1987)",
                    "ویسکوزیته (Pa.s)": round(float(eval_data.get("urbain_viscosity_Pas", 0.0)), 4),
                    "بازه اطمینان ۹۰٪ (Pa.s)": "قطعی (Deterministic)",
                },
                {
                    "روش محاسبه": "مدل کلاسیک Riboud (1981)",
                    "ویسکوزیته (Pa.s)": round(float(eval_data.get("riboud_viscosity_Pas", 0.0)), 4),
                    "بازه اطمینان ۹۰٪ (Pa.s)": "قطعی (Deterministic)",
                },
            ]
        )
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        st.subheader("ترکیب نرمال‌شده (wt% = 100%)")
        wp_df = pd.DataFrame(
            [
                {"اکسید": ox, "درصد وزنی نرمال‌شده (%)": round(float(val), 2)}
                for ox, val in wp_norm.items()
            ]
        )
        st.dataframe(wp_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("موقعیت سرباره روی نمودار شبه‌سه‌تایی CaO-SiO2-Al2O3")
        fig_tern = plot_pseudo_ternary(
            cao=float(wp_norm.get("CaO", cao)),
            sio2=float(wp_norm.get("SiO2", sio2)),
            al2o3=float(wp_norm.get("Al2O3", al2o3)),
        )
        st.pyplot(fig_tern, use_container_width=True)
        plt.close(fig_tern)

    # بخش ۱: تحلیل حساسیت کسر جامد (Einstein-Roscoe)
    st.markdown("---")
    st.subheader("تحلیل حساسیت ویسکوزیته مؤثر با کسر جامد (رابطه Einstein-Roscoe)")
    er_col1, er_col2 = st.columns([1.0, 1.4])
    with er_col1:
        fs_val = st.slider(
            "کسر حجمی فاز جامد معلق (fs):",
            min_value=0.00,
            max_value=0.30,
            value=er_fs,
            step=0.01,
            key="er_fs_slider",
        )
    er_res = agent.engine.calculate_einstein_roscoe_viscosity(
        eta_liq_pas=eval_data["predicted_viscosity_Pas"],
        solid_fraction_fs=fs_val,
        ci_low_pas=ci_low,
        ci_high_pas=ci_high,
    )
    with er_col2:
        em1, em2, em3 = st.columns(3)
        with em1:
            st.metric("ویسکوزیته فاز مذاب (η_liq)", f"{er_res['eta_liq_Pas']:.4f} Pa.s")
        with em2:
            st.metric("ضریب تشدید Einstein-Roscoe", f"{er_res['amplification_factor']:.2f}x", f"fs = {fs_val:.2f}")
        with em3:
            eff_ci_txt = (
                f"CI: [{er_res['ci_low_eff_Pas']:.3f}, {er_res['ci_high_eff_Pas']:.3f}]"
                if er_res["ci_low_eff_Pas"] is not None
                else f"{er_res['eta_eff_Poise']:.2f} Poise"
            )
            st.metric("ویسکوزیته مؤثر (η_eff)", f"{er_res['eta_eff_Pas']:.4f} Pa.s", eff_ci_txt)
    st.caption(f"فرمول: `{er_res['formula']}` | {er_res['warning']}")

    # بخش ۲: تخمین گوگردزدایی (ΔS) در کوره پاتیل
    st.markdown("---")
    st.subheader("تخمین تعادلی گوگردزدایی و جرم گوگرد حذف‌شده در پاتیل (ΔS)")
    d_in1, d_in2, d_in3, d_in4 = st.columns(4)
    with d_in1:
        a_o_val = st.number_input(
            "فعالیت اکسیژن مذاب (a_O):",
            min_value=0.00005,
            max_value=0.01000,
            value=ds_a_o,
            step=0.00010,
            format="%.5f",
            key="ds_a_o",
        )
    with d_in2:
        slag_ratio_val = st.number_input(
            "نسبت سرباره به فولاد (kg/ton):",
            min_value=2.0,
            max_value=50.0,
            value=ds_slag_ratio,
            step=1.0,
            key="ds_slag_ratio",
        )
    with d_in3:
        init_s_val = st.number_input(
            "گوگرد اولیه مذاب (ppm):",
            min_value=10.0,
            max_value=1500.0,
            value=ds_init_s,
            step=10.0,
            key="ds_init_s",
        )
    with d_in4:
        melt_ton_val = st.number_input(
            "وزن ذوب پاتیل (ton):",
            min_value=10.0,
            max_value=350.0,
            value=ds_melt_ton,
            step=10.0,
            key="ds_melt_ton",
        )

    ds_res = agent.engine.estimate_desulfurization(
        log_cs=eval_data["estimated_log_Cs"],
        temp_k=eval_data["temperature_K"],
        a_O=a_o_val,
        slag_ratio_kg_per_ton=slag_ratio_val,
        initial_s_ppm=init_s_val,
        melt_weight_ton=melt_ton_val,
    )
    dm1, dm2, dm3, dm4 = st.columns(4)
    with dm1:
        st.metric("نسبت توزیع گوگرد (Ls)", f"{ds_res['Ls']:.1f}", f"log Ls: {ds_res['log_Ls']:.3f}")
    with dm2:
        st.metric("گوگرد نهایی تعادلی", f"{ds_res['final_s_ppm']:.1f} ppm", f"کاهش: {ds_res['delta_s_ppm']:.1f} ppm")
    with dm3:
        st.metric("درصد گوگردزدایی", f"{ds_res['desulfurization_pct']:.1f}%")
    with dm4:
        st.metric("جرم کل گوگرد حذف‌شده", f"{ds_res['removed_s_kg']:.2f} kg", f"در ذوب {melt_ton_val:.0f} تنی")
    st.caption(ds_res["note"])
    st.markdown("---")
    st.subheader("شبیه‌ساز سینتیک گوگردزدایی و انرژی همزدن آرگون (مدل دو-فیلمی)")
    st.caption(
        "تبدیل سقف تعادلی گوگردزدایی به منحنی واقعی افت گوگرد بر حسب زمان با اتصال توان همزدن آرگون (Pluschkell) به ویسکوزیته مؤثر مدل ML."
    )

    kc1, kc2, kc3, kc4 = st.columns(4)
    with kc1:
        argon_flow_nl = st.slider(
            "دبی گاز آرگون (NL/min)",
            min_value=50,
            max_value=1000,
            value=400,
            step=25,
            key="kin_argon_flow",
        )
    with kc2:
        refining_time_min = st.slider(
            "زمان تصفیه (دقیقه)",
            min_value=5,
            max_value=45,
            value=20,
            step=1,
            key="kin_refining_time",
        )
    with kc3:
        bath_depth_m = st.number_input(
            "عمق حمام مذاب (متر)",
            min_value=1.0,
            max_value=5.0,
            value=2.8,
            step=0.1,
            key="kin_bath_depth",
        )
    with kc4:
        k_cal = st.number_input(
            "ضریب کالیبراسیون پاتیل (k_cal)",
            min_value=0.4,
            max_value=2.0,
            value=1.0,
            step=0.1,
            key="kin_kcal",
            help="برای کالیبره کردن مدل با هندسه پوروس‌پلاگ کارخانه خاص (پیش‌فرض صنعتی = 1.0).",
        )

    _temp_val = float(locals().get("temperature", locals().get("temp", 1600.0)))
    _er_obj = locals().get("er_res")
    _eta_for_kin = (
        _er_obj["eta_eff_Pas"]
        if isinstance(_er_obj, dict) and "eta_eff_Pas" in _er_obj
        else eval_data["predicted_viscosity_Pas"]
    )
    _log_cs_val = eval_data["estimated_log_Cs"]

    _a_o = float(st.session_state.get("ds_a_o", 0.0005))
    _slag_ratio = float(st.session_state.get("ds_slag_ratio", 15.0))
    _init_s = float(st.session_state.get("ds_init_s", 250.0))
    _melt_w = float(st.session_state.get("ds_melt_ton", 100.0))

    kin_res = agent.engine.simulate_desulfurization_kinetics(
        predicted_viscosity_Pas=_eta_for_kin,
        log_Cs=_log_cs_val,
        temperature_C=_temp_val,
        oxygen_activity=_a_o,
        slag_ratio_kg_per_ton=_slag_ratio,
        initial_S_ppm=_init_s,
        melt_weight_ton=_melt_w,
        argon_flow_NL_min=argon_flow_nl,
        bath_depth_m=bath_depth_m,
        refining_time_min=refining_time_min,
        max_time_min=45.0,
        k_calibration_factor=k_cal,
    )

    km1, km2, km3, km4, km5 = st.columns(5)
    km1.metric("توان همزدن (W/ton)", f"{kin_res['stirring_power_W_ton']:.1f}")
    km2.metric(
        f"گوگرد در {int(refining_time_min)} دقیقه (ppm)",
        f"{kin_res['S_at_time_ppm']:.1f}",
        delta=f"تعادل: {kin_res['S_equilibrium_ppm']:.1f}",
        delta_color="off",
    )
    km3.metric("گوگرد حذف‌شده واقعی (kg)", f"{kin_res['removed_S_kinetic_kg']:.2f}")
    km4.metric("تحقق سقف تعادلی (%)", f"{kin_res['approach_to_equilibrium_pct']:.1f}%")
    km5.metric("سهم مقاومت سرباره (%)", f"{kin_res['slag_resistance_pct']:.1f}%")

    st.info(
        f"**رژیم همزدن:** {kin_res['stirring_regime']}  |  **مرحله کنترل‌کننده سرعت:** {kin_res['limiting_step']}  |  "
        f"**ثابت سرعت ظاهری (k_app):** `{kin_res['k_apparent_per_min']:.4f} 1/min`  |  **زمان رسیدن به ۹۰٪ تعادل (t90):** `{kin_res['t90_min']:.1f} min`"
    )

    for w_msg in kin_res["warnings"]:
        st.warning(w_msg)

    kin_low = agent.engine.simulate_desulfurization_kinetics(
        predicted_viscosity_Pas=_eta_for_kin,
        log_Cs=_log_cs_val,
        temperature_C=_temp_val,
        oxygen_activity=_a_o,
        slag_ratio_kg_per_ton=_slag_ratio,
        initial_S_ppm=_init_s,
        melt_weight_ton=_melt_w,
        argon_flow_NL_min=150.0,
        bath_depth_m=bath_depth_m,
        refining_time_min=refining_time_min,
        max_time_min=45.0,
        k_calibration_factor=k_cal,
    )
    kin_high = agent.engine.simulate_desulfurization_kinetics(
        predicted_viscosity_Pas=_eta_for_kin,
        log_Cs=_log_cs_val,
        temperature_C=_temp_val,
        oxygen_activity=_a_o,
        slag_ratio_kg_per_ton=_slag_ratio,
        initial_S_ppm=_init_s,
        melt_weight_ton=_melt_w,
        argon_flow_NL_min=700.0,
        bath_depth_m=bath_depth_m,
        refining_time_min=refining_time_min,
        max_time_min=45.0,
        k_calibration_factor=k_cal,
    )

    fig_kin, ax_kin = plt.subplots(figsize=(7.6, 3.8), dpi=150)
    t_grid = kin_res["time_grid_min"]
    ax_kin.plot(t_grid, kin_low["S_curve_ppm"], color="#94a3b8", ls=":", lw=1.4, label=f"Gentle Stirring (150 NL/min, {kin_low['stirring_power_W_ton']:.0f} W/t)")
    ax_kin.plot(t_grid, kin_high["S_curve_ppm"], color="#10b981", ls="--", lw=1.4, label=f"Strong Emulsification (700 NL/min, {kin_high['stirring_power_W_ton']:.0f} W/t)")
    ax_kin.plot(t_grid, kin_res["S_curve_ppm"], color="#2563eb", lw=2.4, label=f"Current Setting ({argon_flow_nl} NL/min, {kin_res['stirring_power_W_ton']:.1f} W/t)")
    ax_kin.axhline(kin_res["S_equilibrium_ppm"], color="#dc2626", ls="-.", lw=1.3, label=f"Thermodynamic Equilibrium ({kin_res['S_equilibrium_ppm']:.1f} ppm)")
    ax_kin.scatter([refining_time_min], [kin_res["S_at_time_ppm"]], s=75, color="#1d4ed8", edgecolor="white", lw=1.2, zorder=6)
    ax_kin.annotate(
        f"t={refining_time_min}m: {kin_res['S_at_time_ppm']:.1f} ppm",
        xy=(refining_time_min, kin_res["S_at_time_ppm"]),
        xytext=(min(refining_time_min + 3, 33), kin_res["S_at_time_ppm"] + max(8.0, 0.06 * _init_s)),
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0),
    )
    ax_kin.set_xlabel("Ladle Refining Time (min)", fontsize=9.5, fontweight="bold")
    ax_kin.set_ylabel("Dissolved Sulfur in Steel [S] (ppm)", fontsize=9.5, fontweight="bold")
    ax_kin.set_title(f"Desulfurization Kinetics Curve (Effective Slag Viscosity = {_eta_for_kin:.4f} Pa.s)", fontsize=10.2, fontweight="bold")
    ax_kin.set_xlim(0, 45)
    ax_kin.set_ylim(max(0.0, kin_res["S_equilibrium_ppm"] * 0.75), _init_s * 1.08)
    ax_kin.grid(True, ls=":", alpha=0.6)
    ax_kin.legend(fontsize=8.0, loc="upper right", frameon=True)
    plt.tight_layout()
    st.pyplot(fig_kin)
    plt.close(fig_kin)

    st.caption(f"یادداشت علمی: {kin_res['calibration_note']}")

    # بخش ۳: غربالگری تخصصی بتن سبز و خودترمیم‌شونده + ریسک شستشوی فلوراید
    st.markdown("---")
    st.subheader("غربالگری تخصصی بتن سبز، خودترمیم‌شونده و ریسک زیست‌محیطی فلوراید")
    gc = eval_data["green_concrete_screening"]
    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            st.metric("مدول هیدرولیکی (HM)", f"{gc['hydraulic_modulus']:.3f}")
            st.caption(f"فرمول: `{gc['hydraulic_modulus_formula']}`")
            st.markdown(f"**ارزیابی:** {gc['hydraulic_modulus_status']}")
    with g2:
        with st.container(border=True):
            st.metric("شاخص پتانسیل خودترمیم‌شوندگی", f"{gc['self_healing_score']}%", gc["self_healing_level"])
            st.progress(gc["self_healing_score"] / 100.0)
            st.markdown(f"**مبنای شیمیایی:** {gc['self_healing_basis']}")
    with g3:
        with st.container(border=True):
            st.metric("ریسک شستشوی فلوراید (CaF2)", gc["fluoride_leaching_risk"], f"CaF2: {wp_norm.get('CaF2', 0):.2f}%")
            st.markdown(gc["fluoride_warning"])

    st.info(gc["chemistry_only_disclaimer"])

    # بخش ۴: ارزیاب چندکوره‌ای بازگشت سرباره (Multi-Furnace Recycling Router)
    st.markdown("---")
    st.subheader("ارزیاب چندکوره‌ای بازگشت سرباره به کوره (Multi-Furnace Recycling Router)")
    fr = eval_data.get("furnace_recycling", {})
    if fr:
        primary = fr["primary_recommendation"]
        with st.container(border=True):
            fc1, fc2 = st.columns([2.2, 1.0])
            with fc1:
                st.markdown(f"#### بهترین کوره مقصد: {primary['furnace_name']}")
                st.markdown(f"**سقف نسبت مصرف پیشنهادی:** {primary['dosage_limit']}")
                st.caption(primary["rationale"])
            with fc2:
                st.metric(
                    "وضعیت تناسب کوره منتخب",
                    f"{primary['score']}%",
                    primary["status"],
                )

            st.markdown("**افزودنی‌های تکمیلی مورد نیاز کنار سرباره برگشتی:**")
            for add_item in primary["required_additives"]:
                st.markdown(f"- {add_item}")

            st.markdown(f"**الزام آماده‌سازی فیزیکی (متصل به ریسک پودرشوندگی):** {fr['handling_requirement']}")

            if not fr.get("sulfur_measured"):
                st.info(f"**وضعیت گوگرد سرباره (اختیاری / ثبت‌نشده):** {fr['sulfur_note']}")
            elif fr.get("sulfur_level") == "بالا":
                st.error(fr["sulfur_note"])
            else:
                st.success(fr["sulfur_note"])

            st.warning(primary["key_warning"])

        with st.expander("ماتریس ارزیابی تمام کوره‌های مقصد (LF / EAF / BOF / BF / سیمان / القایی)"):
            from html import escape

            status_styles = {
                "بسیار مناسب": "background:rgba(34,197,94,0.18); color:#4ade80; border:1px solid rgba(34,197,94,0.35);",
                "قابل استفاده با محدودیت": "background:rgba(245,158,11,0.18); color:#fbbf24; border:1px solid rgba(245,158,11,0.35);",
                "نامناسب/ممنوع": "background:rgba(239,68,68,0.18); color:#f87171; border:1px solid rgba(239,68,68,0.35);",
            }
            td_style = (
                "padding:10px 8px; border-bottom:1px solid rgba(148,163,184,0.2); "
                "vertical-align:top; white-space:normal; word-wrap:break-word; line-height:1.7;"
            )
            th_style = (
                "padding:10px 8px; border-bottom:2px solid rgba(148,163,184,0.35); "
                "background:rgba(148,163,184,0.08); text-align:right;"
            )

            rows_html = []
            for f in fr.get("all_furnaces", []):
                st_css = status_styles.get(f["status"], "background:rgba(148,163,184,0.18);")
                badge = (
                    f'<span style="display:inline-block; padding:3px 8px; border-radius:6px; '
                    f'font-size:0.8rem; {st_css}">{escape(str(f["status"]))}</span>'
                )
                row_str = (
                    "<tr>"
                    f'<td style="{td_style} font-weight:600;">{escape(str(f["furnace_name"]))}</td>'
                    f'<td style="{td_style}">{badge}</td>'
                    f'<td style="{td_style} text-align:center; direction:ltr;">{f["score"]}%</td>'
                    f'<td style="{td_style}">{escape(str(f["dosage_limit"]))}</td>'
                    f'<td style="{td_style}">{escape(str(f["required_additives_short"]))}</td>'
                    f'<td style="{td_style}">{escape(str(f["key_warning"]))}</td>'
                    "</tr>"
                )
                rows_html.append(row_str)

            table_html = (
                '<div style="width:100%; overflow-x:auto; direction:rtl;">'
                '<table style="width:100%; border-collapse:collapse; direction:rtl; text-align:right; font-size:0.88rem; table-layout:fixed;">'
                "<thead><tr>"
                f'<th style="{th_style} width:18%;">کوره مقصد</th>'
                f'<th style="{th_style} width:12%;">وضعیت تناسب</th>'
                f'<th style="{th_style} width:6%; text-align:center;">امتیاز</th>'
                f'<th style="{th_style} width:17%;">سقف مصرف پیشنهادی</th>'
                f'<th style="{th_style} width:15%;">افزودنی‌های تکمیلی</th>'
                f'<th style="{th_style} width:32%;">هشدار کلیدی</th>'
                "</tr></thead>"
                f'<tbody>{"".join(rows_html)}</tbody>'
                "</table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

    # ماتریس اولویت‌بندی صنایع
    st.markdown("---")
    st.subheader("ماتریس تصمیم‌گیری بازیافت و اولویت‌بندی صنایع")

    reuse_routes = score_industrial_reuse(eval_data)
    top_route = reuse_routes[0]

    st.success(
        f"**اولویت اول پیشنهادی: {top_route['title']} "
        f"(امتیاز تناسب: {top_route['score']}%)**  \n"
        f"{top_route['reason']}"
    )

    col_a, col_b = st.columns(2)
    for idx, route in enumerate(reuse_routes):
        target_col = col_a if idx % 2 == 0 else col_b
        with target_col:
            with st.container(border=True):
                st.markdown(f"#### {route['title']}")
                st.caption(f"وضعیت: **{route['status']}** | امتیاز تناسب: **{route['score']}%**")
                st.progress(route["score"] / 100.0)
                st.markdown(f"**دلیل فنی:** {route['reason']}")
                st.markdown(f"**پیش‌نیاز اجرایی:** {route['action']}")

    with st.expander("جزئیات و هشدارهای تکمیلی بازیافت (خروجی موتور متالورژیکی)"):
        for rec in eval_data.get("recycling_recommendations", []):
            st.markdown(f"- {rec}")

    # به‌روزرسانی مقادیر در eval_data قبل از ساخت گزارش دانلودی
    eval_data["desulfurization"] = ds_res
    eval_data["einstein_roscoe"] = er_res
    report_md = build_technical_report(eval_data, reuse_routes)
    st.download_button(
        label="دانلود گزارش فنی کامل این نمونه (Markdown)",
        data=report_md.encode("utf-8"),
        file_name="LFS_Slag_Report.md",
        mime="text/markdown",
    )


# ------------------------------------------
# تب ۲: شبیه‌ساز افزودنی و موازنه جرم
# ------------------------------------------
with tab2:
    st.subheader("شبیه‌سازی افزودن اکسیدهای اصلاح‌کننده (بر اساس موازنه جرم)")

    c1, c2, c3 = st.columns([1.2, 1.5, 1.0])
    with c1:
        selected_ox = st.selectbox(
            "اکسید افزودنی:",
            options=["CaO", "Al2O3", "CaF2", "MgO", "SiO2"],
            index=0,
        )
    with c2:
        max_dose = st.slider(
            "حداکثر دوز افزودنی (kg به ازای 100 kg سرباره):",
            min_value=1.0,
            max_value=20.0,
            value=10.0,
            step=1.0,
        )
    with c3:
        sim_steps = st.slider("تعداد گام‌ها:", min_value=5, max_value=25, value=11)

    sim_rows = agent.engine.simulate_additive(
        base_comp=base_comp,
        temperature=float(temperature),
        additive_oxide=selected_ox,
        max_kg_per_100kg=float(max_dose),
        steps=int(sim_steps),
    )
    sim_df = pd.DataFrame(sim_rows)

    dose_col = next(
        (c for c in sim_df.columns if any(k in c.lower() for k in ("kg", "dose", "add"))),
        None,
    )
    if dose_col is None:
        dose_col = "Dose_kg_per_100kg"
        sim_df[dose_col] = np.linspace(0.0, float(max_dose), len(sim_df))

    chart_df = sim_df.set_index(dose_col)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown(f"**تغییرات ویسکوزیته (Pa.s) با افزودن {selected_ox}**")
        if "Viscosity_Pas" in chart_df.columns:
            st.line_chart(chart_df[["Viscosity_Pas"]])
    with ch2:
        st.markdown(f"**تغییرات ظرفیت گوگردزدایی (log Cs) با افزودن {selected_ox}**")
        if "log_Cs" in chart_df.columns:
            st.line_chart(chart_df[["log_Cs"]])

    wp_norm = eval_data.get("weight_percent", {})
    c0 = float(wp_norm.get("CaO", cao))
    s0 = float(wp_norm.get("SiO2", sio2))
    a0 = float(wp_norm.get("Al2O3", al2o3))
    c1_val = c0 + (float(max_dose) if selected_ox == "CaO" else 0.0)
    s1_val = s0 + (float(max_dose) if selected_ox == "SiO2" else 0.0)
    a1_val = a0 + (float(max_dose) if selected_ox == "Al2O3" else 0.0)

    t_left, t_right = st.columns([1.0, 1.2])
    with t_left:
        st.markdown(f"**مسیر جابه‌جایی روی نمودار سه‌تایی (+{max_dose:.0f} kg {selected_ox})**")
        fig_traj = plot_pseudo_ternary(
            cao=c0,
            sio2=s0,
            al2o3=a0,
            target_point=(c1_val, s1_val, a1_val),
            target_label=f"After +{max_dose:.0f} kg {selected_ox}",
        )
        st.pyplot(fig_traj, use_container_width=True)
        plt.close(fig_traj)
        if selected_ox in ("MgO", "CaF2"):
            st.caption(
                f"نکته: افزودن {selected_ox} نسبت داخلی CaO/SiO2/Al2O3 را تغییر نمی‌دهد و عمود بر صفحه سه‌تایی عمل می‌کند."
            )

    with t_right:
        st.markdown("**مقایسه سریع همه ۵ افزودنی (+5 kg در 100 kg سرباره)**")
        advisor_rows = agent.run_additive_advisor(
            base_comp=base_comp, temperature=float(temperature), dose_kg_per_100kg=5.0
        )
        adv_df = pd.DataFrame(advisor_rows).rename(
            columns={
                "additive": "افزودنی",
                "oxide": "اکسید",
                "new_wt_pct": "درصد جدید (%)",
                "new_viscosity_Pas": "ویسکوزیته جدید (Pa.s)",
                "delta_viscosity_pct": "تغییر ویسکوزیته (%)",
                "new_log_Cs": "log Cs جدید",
                "delta_log_Cs": "تغییر log Cs",
                "new_mannesmann": "شاخص مانسمان جدید",
                "in_domain": "درون دامنه؟",
            }
        )
        st.dataframe(adv_df, use_container_width=True, hide_index=True)

    with st.expander("جدول عددی کامل گام‌های شبیه‌سازی"):
        st.dataframe(sim_df, use_container_width=True, hide_index=True)


# ------------------------------------------
# تب ۳: بهینه‌سازی معکوس (Inverse Design) و پیشنهاد شارژ اقتصادی
# ------------------------------------------
with tab3:
    st.subheader("بهینه‌سازی معکوس (Inverse Design) و محاسبه کم‌هزینه‌ترین نسخه شارژ")
    st.caption(
        "الگوریتم تکامل تفاضلی (SciPy Differential Evolution) با در نظر گرفتن قیمت بازار مواد، حفاظت نسوز و جریمه زیست‌محیطی فلوئورین، بهینه‌ترین ترکیب افزودنی‌ها را برای رسیدن به اهداف متالورژیکی محاسبه می‌کند."
    )

    o1, o2, o3 = st.columns(3)
    with o1:
        vis_range = st.slider(
            "بازه هدف ویسکوزیته (Pa.s):",
            min_value=0.03,
            max_value=0.60,
            value=(0.06, 0.22),
            step=0.01,
        )
        min_log_cs_target = st.slider(
            "حداقل ظرفیت گوگردزدایی هدف (log Cs):",
            min_value=-3.00,
            max_value=-1.50,
            value=-2.10,
            step=0.05,
        )
    with o2:
        max_caf2_limit = st.slider(
            "سقف مجاز CaF2 در سرباره نهایی (%):",
            min_value=0.0,
            max_value=8.0,
            value=4.5,
            step=0.5,
        )
        mgo_range = st.slider(
            "بازه ایمن MgO برای حفاظت نسوز (%):",
            min_value=3.0,
            max_value=14.0,
            value=(6.0, 11.0),
            step=0.5,
        )
    with o3:
        max_total_add = st.slider(
            "حداکثر مجموع افزودنی مجاز (kg در 100 kg سرباره):",
            min_value=2.0,
            max_value=35.0,
            value=20.0,
            step=1.0,
        )
        caf2_penalty = st.number_input(
            "جریمه زیست‌محیطی/نسوز مصرف CaF2 ($/kg):",
            min_value=0.0,
            max_value=5.0,
            value=0.50,
            step=0.10,
        )

    with st.expander("تنظیم قیمت واحد افزودنی‌ها در بازار (دلار بر کیلوگرم)"):
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            price_cao = st.number_input("CaO ($/kg)", min_value=0.01, max_value=5.0, value=0.14, step=0.02)
        with p2:
            price_al2o3 = st.number_input("Al2O3 ($/kg)", min_value=0.01, max_value=5.0, value=0.45, step=0.05)
        with p3:
            price_caf2 = st.number_input("CaF2 ($/kg)", min_value=0.01, max_value=5.0, value=0.55, step=0.05)
        with p4:
            price_mgo = st.number_input("MgO ($/kg)", min_value=0.01, max_value=5.0, value=0.38, step=0.02)
        with p5:
            price_sio2 = st.number_input("SiO2 ($/kg)", min_value=0.01, max_value=5.0, value=0.08, step=0.02)

    run_opt = st.button("اجرای بهینه‌سازی معکوس و محاسبه کم‌هزینه‌ترین شارژ", type="primary")

    if run_opt:
        with st.spinner("در حال اجرای الگوریتم تکامل تفاضلی روی مدل یادگیری ماشین و ترمودینامیک..."):
            opt_res = agent.engine.optimize_additive_charge(
                base_comp=base_comp,
                temperature=float(temperature),
                target_vis_min=float(vis_range[0]),
                target_vis_max=float(vis_range[1]),
                min_log_cs=float(min_log_cs_target),
                max_caf2_wt=float(max_caf2_limit),
                min_mgo_wt=float(mgo_range[0]),
                max_mgo_wt=float(mgo_range[1]),
                max_total_added_kg=float(max_total_add),
                unit_prices={
                    "CaO": price_cao,
                    "Al2O3": price_al2o3,
                    "CaF2": price_caf2,
                    "MgO": price_mgo,
                    "SiO2": price_sio2,
                },
                caf2_env_penalty_per_kg=float(caf2_penalty),
            )
        st.session_state["last_opt_res"] = opt_res

    if "last_opt_res" in st.session_state:
        opt_res = st.session_state["last_opt_res"]
        base_ev = opt_res["base_evaluation"]
        opt_ev = opt_res["optimized_evaluation"]

        if opt_res["feasible"]:
            st.success(
                "نسخه شارژ بهینه با تحقق کامل تمامی قیدهای ویسکوزیته، گوگردزدایی، حفاظت نسوز و دامنه معتبر مدل یافت شد."
            )
        else:
            warn_txt = "\n".join(f"- {u}" for u in opt_res["unmet_constraints"])
            st.warning(
                f"بهترین مصالحه ممکن با محدودیت‌های فعلی محاسبه شد، اما موارد زیر به‌طور کامل محقق نشدند:\n{warn_txt}"
            )

        oc1, oc2, oc3, oc4 = st.columns(4)
        with oc1:
            st.metric(
                "هزینه مواد (در 100 kg سرباره)",
                f"${opt_res['material_cost_usd_per_100kg']:.2f}",
                f"${opt_res['material_cost_usd_per_ton_slag']:.1f} / ton slag",
            )
        with oc2:
            st.metric(
                "مجموع افزودنی پیشنهادی",
                f"{opt_res['total_added_kg_per_100kg']:.2f} kg",
                "به ازای 100 kg سرباره",
            )
        with oc3:
            opt_ci_l = opt_ev.get("viscosity_ci_low_Pas")
            opt_ci_h = opt_ev.get("viscosity_ci_high_Pas")
            opt_ci_txt = f"CI: [{opt_ci_l:.3f}, {opt_ci_h:.3f}]" if opt_ci_l is not None else ""
            st.metric(
                "ویسکوزیته پس از اصلاح",
                f"{opt_ev['predicted_viscosity_Pas']:.4f} Pa.s",
                opt_ci_txt,
            )
        with oc4:
            st.metric(
                "log Cs پس از اصلاح",
                f"{opt_ev['estimated_log_Cs']:.3f}",
                f"تغییر: {opt_ev['estimated_log_Cs'] - base_ev['estimated_log_Cs']:+.3f}",
            )

        r_left, r_right = st.columns([1.2, 1.0])
        with r_left:
            st.markdown("**نسخه شارژ پیشنهادی و تفکیک هزینه**")
            recipe_rows = []
            for ox, kg in opt_res["recommended_additives_kg_per_100kg"].items():
                recipe_rows.append(
                    {
                        "اکسید افزودنی": ox,
                        "مقدار پیشنهادی (kg / 100kg)": kg,
                        "هزینه مستقیم ($)": opt_res["cost_breakdown_usd_per_100kg"][ox],
                    }
                )
            st.dataframe(pd.DataFrame(recipe_rows), use_container_width=True, hide_index=True)

            st.markdown("**مقایسه خواص سرباره پیش و پس از اعمال شارژ بهینه**")
            comp_rows = [
                {
                    "شاخص": "ویسکوزیته (Pa.s)",
                    "سرباره پایه": base_ev["predicted_viscosity_Pas"],
                    "سرباره بهینه‌شده": opt_ev["predicted_viscosity_Pas"],
                },
                {
                    "شاخص": "ظرفیت گوگردزدایی (log Cs)",
                    "سرباره پایه": base_ev["estimated_log_Cs"],
                    "سرباره بهینه‌شده": opt_ev["estimated_log_Cs"],
                },
                {
                    "شاخص": "بازیسیته نوری (OB)",
                    "سرباره پایه": base_ev["optical_basicity"],
                    "سرباره بهینه‌شده": opt_ev["optical_basicity"],
                },
                {
                    "شاخص": "شاخص مانسمان",
                    "سرباره پایه": base_ev["mannesmann_index"],
                    "سرباره بهینه‌شده": opt_ev["mannesmann_index"],
                },
                {
                    "شاخص": "CaO / Al2O3 / SiO2 (wt%)",
                    "سرباره پایه": f"{base_ev['weight_percent']['CaO']:.1f} / {base_ev['weight_percent']['Al2O3']:.1f} / {base_ev['weight_percent']['SiO2']:.1f}",
                    "سرباره بهینه‌شده": f"{opt_ev['weight_percent']['CaO']:.1f} / {opt_ev['weight_percent']['Al2O3']:.1f} / {opt_ev['weight_percent']['SiO2']:.1f}",
                },
                {
                    "شاخص": "MgO / CaF2 (wt%)",
                    "سرباره پایه": f"{base_ev['weight_percent']['MgO']:.1f} / {base_ev['weight_percent']['CaF2']:.1f}",
                    "سرباره بهینه‌شده": f"{opt_ev['weight_percent']['MgO']:.1f} / {opt_ev['weight_percent']['CaF2']:.1f}",
                },
            ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        with r_right:
            st.markdown("**مسیر انتقال سرباره به ناحیه بهینه (نمودار شبه‌سه‌تایی)**")
            b_wp = base_ev["weight_percent"]
            o_wp = opt_ev["weight_percent"]
            fig_opt = plot_pseudo_ternary(
                cao=float(b_wp["CaO"]),
                sio2=float(b_wp["SiO2"]),
                al2o3=float(b_wp["Al2O3"]),
                target_point=(float(o_wp["CaO"]), float(o_wp["SiO2"]), float(o_wp["Al2O3"])),
                target_label="Optimized Slag",
            )
            st.pyplot(fig_opt, use_container_width=True)
            plt.close(fig_opt)


# ------------------------------------------
# تب ۴: تحلیل دسته‌ای XRF (کل شیفت)
# ------------------------------------------
with tab4:
    st.subheader("تحلیل دسته‌ای آنالیز XRF و مدیریت اقتصادی کل شیفت")
    st.caption(
        "فایل CSV شامل ستون‌های CaO، Al2O3، SiO2، MgO، CaF2، FeO، MnO و Temperature_C (و اختیاری Heat_ID، Initial_S_ppm و Slag_S_wt) را آپلود کنید یا فایل نمونه ۲۰ ذوبه صنعتی را بارگذاری نمایید."
    )

    sample_20_df = ensure_sample_csv_exists()

    up_col1, up_col2, up_col3 = st.columns([1.8, 1.0, 1.0])
    with up_col1:
        uploaded_csv = st.file_uploader("آپلود فایل XRF شیفت (CSV):", type=["csv"])
    with up_col2:
        st.write("")
        st.write("")
        if st.button("بارگذاری فایل نمونه ۲۰ ذوبه", use_container_width=True):
            st.session_state["batch_input_df"] = sample_20_df.copy()
            st.session_state.pop("batch_eval_df", None)
            st.session_state.pop("batch_opt_df", None)
    with up_col3:
        st.write("")
        st.write("")
        st.download_button(
            label="دانلود فایل نمونه ۲۰ ذوبه (CSV)",
            data=sample_20_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="sample_xrf_20_heats.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_csv is not None:
        try:
            loaded_df = pd.read_csv(uploaded_csv)
            st.session_state["batch_input_df"] = loaded_df
        except Exception as exc:
            st.error(f"خطا در خواندن فایل CSV: {exc}")

    batch_input_df = st.session_state.get("batch_input_df")

    if batch_input_df is not None:
        st.markdown(f"**پیش‌نمایش داده‌های ورودی شیفت ({len(batch_input_df)} ذوب):**")
        st.dataframe(batch_input_df.head(10), use_container_width=True, hide_index=True)

        with st.expander("تنظیمات فرآیندی شیفت برای محاسبه ΔS و بهینه‌سازی کل شیفت"):
            bp1, bp2, bp3, bp4 = st.columns(4)
            with bp1:
                b_slag_ratio = st.number_input("نسبت سرباره (kg/ton):", min_value=5.0, max_value=40.0, value=15.0, step=1.0, key="b_sr")
            with bp2:
                b_melt_ton = st.number_input("وزن میانگین هر ذوب (ton):", min_value=10.0, max_value=300.0, value=100.0, step=10.0, key="b_mt")
            with bp3:
                b_a_o = st.number_input("فعالیت اکسیژن (a_O):", min_value=0.00005, max_value=0.01, value=0.0005, step=0.0001, format="%.5f", key="b_ao")
            with bp4:
                b_baseline_flux_cost_per_ton_slag = st.number_input(
                    "هزینه مبنای شارژ سنتی (بدون بهینه‌ساز، $/ton slag):",
                    min_value=5.0,
                    max_value=100.0,
                    value=28.0,
                    step=1.0,
                    key="b_base_cost",
                )

        # دو دکمه مجزا برای جلوگیری از قفل شدن صفحه
        act_c1, act_c2 = st.columns(2)
        with act_c1:
            btn_fast_eval = st.button("ارزیابی سریع کل شیفت", type="primary", use_container_width=True)
        with act_c2:
            btn_batch_opt = st.button("بهینه‌سازی اقتصادی کل شیفت", use_container_width=True)

        def _extract_heat_row(row: pd.Series, idx: int) -> tuple[str, dict, float, float, float | None]:
            heat_id = str(row.get("Heat_ID", f"Heat-{idx + 1}"))
            comp = {
                "CaO": float(row.get("CaO", 0.0)),
                "Al2O3": float(row.get("Al2O3", 0.0)),
                "SiO2": float(row.get("SiO2", 0.0)),
                "MgO": float(row.get("MgO", 0.0)),
                "CaF2": float(row.get("CaF2", 0.0)),
                "FeO": float(row.get("FeO", 0.0)),
                "MnO": float(row.get("MnO", 0.0)),
            }
            temp_val = float(row.get("Temperature_C", row.get("Temperature", 1600.0)))
            if temp_val > 1800:
                temp_val = temp_val - 273.15
            init_s = float(row.get("Initial_S_ppm", 250.0))

            slag_s_raw = row.get("Slag_S_wt", row.get("S_slag", None))
            slag_s = None if pd.isna(slag_s_raw) else float(slag_s_raw)
            return heat_id, comp, temp_val, init_s, slag_s

        # دکمه ۱: ارزیابی سریع کل شیفت (آنی)
        if btn_fast_eval:
            eval_rows = []
            for idx, row in batch_input_df.iterrows():
                heat_id, comp, temp_c, init_s, slag_s = _extract_heat_row(row, idx)
                ev = agent.engine.evaluate_slag(
                    **comp,
                    temperature=temp_c,
                    a_O=b_a_o,
                    slag_ratio_kg_per_ton=b_slag_ratio,
                    initial_s_ppm=init_s,
                    melt_weight_ton=b_melt_ton,
                    slag_sulfur_wt=slag_s,
                )
                routes = score_industrial_reuse(ev)
                ds = ev["desulfurization"]
                gc = ev["green_concrete_screening"]
                fr = ev["furnace_recycling"]
                c_lo = ev.get("viscosity_ci_low_Pas")
                c_hi = ev.get("viscosity_ci_high_Pas")
                ci_text = f"[{c_lo:.3f}, {c_hi:.3f}]" if c_lo is not None and c_hi is not None else "N/A"

                eval_rows.append(
                    {
                        "شناسه ذوب": heat_id,
                        "دما (°C)": round(temp_c, 1),
                        "ویسکوزیته (Pa.s)": ev["predicted_viscosity_Pas"],
                        "بازه اطمینان ۹۰٪": ci_text,
                        "وضعیت دامنه (OOD)": "درون دامنه" if ev["in_domain"] else "خارج از دامنه (OOD)",
                        "log Cs": ev["estimated_log_Cs"],
                        "گوگرد حذف‌شده (kg)": ds["removed_s_kg"],
                        "درصد گوگردزدایی (%)": ds["desulfurization_pct"],
                        "مدول هیدرولیکی (HM)": gc["hydraulic_modulus"],
                        "پتانسیل خودترمیم‌شوندگی (%)": gc["self_healing_score"],
                        "ریسک فلوراید": gc["fluoride_leaching_risk"],
                        "آماده بتن سبز؟": "بله" if gc["ready_for_green_concrete"] else "خیر",
                        "بهترین کوره مقصد": fr["target_furnace_short"],
                        "سقف مصرف پیشنهادی": fr["dosage_limit"],
                        "الزام آماده‌سازی/افزودنی": f"{fr['handling_short']} | {fr['required_additives_short']}",
                        "اولویت اول بازیافت": routes[0]["title"],
                        "امتیاز بازیافت (%)": routes[0]["score"],
                    }
                )
            st.session_state["batch_eval_df"] = pd.DataFrame(eval_rows)

        # دکمه ۲: بهینه‌سازی اقتصادی کل شیفت (با نوار پیشرفت)
        if btn_batch_opt:
            prog_bar = st.progress(0.0)
            prog_txt = st.empty()
            opt_rows = []
            n_total = len(batch_input_df)
            slag_ton_per_heat = (b_slag_ratio * b_melt_ton) / 1000.0

            for idx, row in batch_input_df.iterrows():
                heat_id, comp, temp_c, init_s, slag_s = _extract_heat_row(row, idx)
                prog_txt.caption(f"در حال بهینه‌سازی اقتصادی ذوب {heat_id} ({idx + 1} از {n_total})...")

                opt_r = agent.engine.optimize_additive_charge(
                    base_comp=comp,
                    temperature=temp_c,
                    target_vis_min=float(vis_range[0]),
                    target_vis_max=float(vis_range[1]),
                    min_log_cs=float(min_log_cs_target),
                    max_caf2_wt=float(max_caf2_limit),
                    min_mgo_wt=float(mgo_range[0]),
                    max_mgo_wt=float(mgo_range[1]),
                    max_total_added_kg=float(max_total_add),
                    unit_prices={
                        "CaO": price_cao,
                        "Al2O3": price_al2o3,
                        "CaF2": price_caf2,
                        "MgO": price_mgo,
                        "SiO2": price_sio2,
                    },
                    caf2_env_penalty_per_kg=float(caf2_penalty),
                    fast_mode=True,
                )

                base_ev = opt_r["base_evaluation"]
                opt_ev = opt_r["optimized_evaluation"]
                ds_base = agent.engine.estimate_desulfurization(
                    log_cs=base_ev["estimated_log_Cs"],
                    temp_k=base_ev["temperature_K"],
                    a_O=b_a_o,
                    slag_ratio_kg_per_ton=b_slag_ratio,
                    initial_s_ppm=init_s,
                    melt_weight_ton=b_melt_ton,
                )
                gc_base = base_ev["green_concrete_screening"]
                fr_base = agent.engine.recommend_furnace_recycling(
                    wt=base_ev["weight_percent"],
                    dusting_risk_level=base_ev["dusting_risk_level"],
                    fluoride_leaching_risk=gc_base["fluoride_leaching_risk"],
                    estimated_log_cs=base_ev["estimated_log_Cs"],
                    slag_sulfur_wt=slag_s,
                )
                routes = score_industrial_reuse(base_ev)
                adds = opt_r["recommended_additives_kg_per_100kg"]

                opt_cost_per_heat = opt_r["material_cost_usd_per_ton_slag"] * slag_ton_per_heat
                baseline_cost_per_heat = b_baseline_flux_cost_per_ton_slag * slag_ton_per_heat
                lime_recovery_val = (
                    (base_ev["weight_percent"]["CaO"] / 100.0) * 0.5 * (slag_ton_per_heat * 1000.0) * price_cao
                    if (base_ev["FeO_plus_MnO"] <= 2.5 and base_ev["weight_percent"]["CaO"] >= 45.0)
                    else 0.0
                )
                savings_heat = max(0.0, baseline_cost_per_heat - opt_cost_per_heat) + lime_recovery_val

                c_lo = base_ev.get("viscosity_ci_low_Pas")
                c_hi = base_ev.get("viscosity_ci_high_Pas")
                ci_text = f"[{c_lo:.3f}, {c_hi:.3f}]" if c_lo is not None and c_hi is not None else "N/A"

                opt_rows.append(
                    {
                        "شناسه ذوب": heat_id,
                        "ویسکوزیته پایه (Pa.s)": base_ev["predicted_viscosity_Pas"],
                        "بازه اطمینان ۹۰٪": ci_text,
                        "ویسکوزیته بهینه (Pa.s)": opt_ev["predicted_viscosity_Pas"],
                        "وضعیت دامنه (OOD)": "درون دامنه" if base_ev["in_domain"] else "خارج از دامنه (OOD)",
                        "گوگرد حذف‌شده (kg)": ds_base["removed_s_kg"],
                        "مدول هیدرولیکی (HM)": gc_base["hydraulic_modulus"],
                        "خودترمیم‌شوندگی (%)": gc_base["self_healing_score"],
                        "ریسک فلوراید": gc_base["fluoride_leaching_risk"],
                        "آماده بتن سبز؟": "بله" if gc_base["ready_for_green_concrete"] else "خیر",
                        "بهترین کوره مقصد": fr_base["target_furnace_short"],
                        "سقف مصرف پیشنهادی": fr_base["dosage_limit"],
                        "الزام آماده‌سازی/افزودنی": f"{fr_base['handling_short']} | {fr_base['required_additives_short']}",
                        "CaO پیشنهادی (kg/100kg)": adds["CaO"],
                        "Al2O3 پیشنهادی (kg/100kg)": adds["Al2O3"],
                        "CaF2 پیشنهادی (kg/100kg)": adds["CaF2"],
                        "MgO پیشنهادی (kg/100kg)": adds["MgO"],
                        "هزینه شارژ بهینه ($/ذوب)": round(opt_cost_per_heat, 2),
                        "برآورد صرفه‌جویی ($/ذوب)": round(savings_heat, 2),
                        "اولویت بازیافت": routes[0]["title"],
                    }
                )
                prog_bar.progress((idx + 1) / max(1, n_total))

            prog_txt.caption("بهینه‌سازی اقتصادی کل شیفت با موفقیت تکمیل شد.")
            st.session_state["batch_opt_df"] = pd.DataFrame(opt_rows)

        # نمایش نتایج ارزیابی سریع
        if "batch_eval_df" in st.session_state:
            bdf = st.session_state["batch_eval_df"]
            st.markdown("---")
            st.subheader("نتایج ارزیابی سریع کل شیفت")

            n_green = int((bdf["آماده بتن سبز؟"] == "بله").sum())
            n_ood = int((bdf["وضعیت دامنه (OOD)"] != "درون دامنه").sum())
            n_fl_high = int((bdf["ریسک فلوراید"] == "بالا").sum())
            total_s_kg = float(bdf["گوگرد حذف‌شده (kg)"].sum())

            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                st.metric("تعداد کل ذوب‌ها", f"{len(bdf)} ذوب")
            with sc2:
                st.metric("ذوب‌های آماده بتن سبز", f"{n_green} ذوب", f"{n_green / max(1, len(bdf)) * 100:.0f}% کل شیفت")
            with sc3:
                st.metric("ذوب‌های پرریسک (OOD / فلوراید بالا)", f"{n_ood} OOD | {n_fl_high} فلوراید")
            with sc4:
                st.metric("مجموع گوگرد حذف‌شده شیفت", f"{total_s_kg:.1f} kg")

            st.dataframe(bdf, use_container_width=True, hide_index=True)
            st.download_button(
                label="دانلود جدول ارزیابی کل شیفت (CSV سازگار با اکسل فارسی)",
                data=bdf.to_csv(index=False).encode("utf-8-sig"),
                file_name="LFS_Shift_Fast_Evaluation.csv",
                mime="text/csv",
            )

        # نمایش نتایج بهینه‌سازی اقتصادی کل شیفت
        if "batch_opt_df" in st.session_state:
            odf = st.session_state["batch_opt_df"]
            st.markdown("---")
            st.subheader("نتایج بهینه‌سازی اقتصادی کل شیفت")

            total_savings = float(odf["برآورد صرفه‌جویی ($/ذوب)"].sum())
            total_opt_cost = float(odf["هزینه شارژ بهینه ($/ذوب)"].sum())
            n_green_o = int((odf["آماده بتن سبز؟"] == "بله").sum())
            n_risk_o = int(((odf["وضعیت دامنه (OOD)"] != "درون دامنه") | (odf["ریسک فلوراید"] == "بالا")).sum())

            om1, om2, om3, om4 = st.columns(4)
            with om1:
                st.metric("جمع کل صرفه‌جویی اقتصادی شیفت", f"${total_savings:,.1f}", "کاهش شارژ + بازیابی آهک")
            with om2:
                st.metric("هزینه کل شارژ بهینه شیفت", f"${total_opt_cost:,.1f}")
            with om3:
                st.metric("ذوب‌های آماده بتن سبز", f"{n_green_o} از {len(odf)} ذوب")
            with om4:
                st.metric("ذوب‌های پرریسک (OOD یا فلوراید بالا)", f"{n_risk_o} ذوب")

            st.caption(
                "مبنای برآورد صرفه‌جویی: اختلاف هزینه شارژ بهینه نسبت به هزینه مبنای شارژ سنتی + ارزش اقتصادی بازیابی ۵۰٪ آهک موجود در سرباره‌های واجد شرایط بازگشت داخلی."
            )
            st.dataframe(odf, use_container_width=True, hide_index=True)
            st.download_button(
                label="دانلود جدول بهینه‌سازی اقتصادی کل شیفت (CSV سازگار با اکسل فارسی)",
                data=odf.to_csv(index=False).encode("utf-8-sig"),
                file_name="LFS_Shift_Economic_Optimization.csv",
                mime="text/csv",
            )
    else:
        st.info("برای شروع، یک فایل CSV آپلود کنید یا روی دکمه «بارگذاری فایل نمونه ۲۰ ذوبه» کلیک کنید.")


# ------------------------------------------
# تب ۵: مشاوره با AI Agent (مجهز به پایگاه دانش RAG)
# ------------------------------------------
with tab5:
    st.subheader("گفت‌وگو با دستیار هوشمند متالورژیکی (AI Agent + پایگاه دانش RAG)")
    rag_stats = agent.rag.get_stats()
    st.caption(
        f"ایجنت قبل از پاسخ‌گویی، ترکیب فعلی سایدبار را با مدل یادگیری ماشین، ارزیاب چندکوره‌ای، روابط ترمودینامیکی و پایگاه دانش "
        f"(**{rag_stats['n_documents']} سند** | **{rag_stats['n_chunks']} قطعه دانش**) تحلیل و مستندسازی می‌کند."
    )

    with st.expander("مدیریت پایگاه دانش (RAG) و آپلود مقالات PDF / استانداردها"):
        rc1, rc2 = st.columns([1.8, 1.0])
        with rc1:
            kb_uploads = st.file_uploader(
                "افزودن مقاله یا استاندارد جدید به پوشه knowledge_base (فرمت PDF، MD یا TXT):",
                type=["pdf", "md", "txt"],
                accept_multiple_files=True,
                key="kb_uploader",
            )
            if st.button("ذخیره و ایندکس فایل‌های انتخاب‌شده", disabled=not kb_uploads):
                saved_names = []
                kb_dir = Path(rag_stats["kb_dir"])
                kb_dir.mkdir(parents=True, exist_ok=True)
                for uf in kb_uploads:
                    target_path = kb_dir / uf.name
                    target_path.write_bytes(uf.getvalue())
                    saved_names.append(uf.name)
                new_stats = agent.reload_knowledge_base()
                st.success(
                    f"فایل‌های {', '.join(saved_names)} ذخیره و ایندکس شدند "
                    f"(کل پایگاه دانش: {new_stats['n_documents']} سند / {new_stats['n_chunks']} قطعه)."
                )
        with rc2:
            st.checkbox(
                "فعال‌سازی بازیابی مستند (RAG)",
                value=True,
                key="use_rag_toggle",
            )
            st.slider(
                "تعداد قطعات مرجع در هر پاسخ:",
                min_value=1,
                max_value=6,
                value=3,
                key="rag_top_k",
            )
            if st.button("بازسازی دستی ایندکس پایگاه دانش", use_container_width=True):
                rebuilt = agent.reload_knowledge_base()
                st.info(
                    f"ایندکس بازسازی شد: {rebuilt['n_documents']} سند و {rebuilt['n_chunks']} قطعه."
                )

        current_kb_stats = agent.rag.get_stats()
        st.markdown("**اسناد فعال در پایگاه دانش:**")
        st.write(", ".join(f"`{f}`" for f in current_kb_stats["files"]))
        if current_kb_stats["warnings"]:
            for rw in current_kb_stats["warnings"]:
                st.warning(rw)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "سلام. ترکیب شیمیایی و دمای سرباره را از پنل کناری تنظیم کنید و هر سؤالی درباره اصلاح ویسکوزیته، گوگردزدایی، حفاظت نسوز، بازگشت به کوره‌های مقصد (LF/EAF/BOF/BF/سیمان)، حدود استاندارد فلوراید یا بتن خودترمیم‌شونده دارید بپرسید.",
                "meta": None,
                "warning": None,
                "rag_sources": [],
            }
        ]

    b1, b2, b3, b4 = st.columns(4)
    quick_prompt = None
    with b1:
        if st.button("بهبود گوگردزدایی و سیالیت؟", use_container_width=True):
            quick_prompt = "برای بهبود هم‌زمان گوگردزدایی و سیالیت این سرباره چه افزودنی و به چه مقدار پیشنهاد می‌دهی؟"
    with b2:
        if st.button("بهترین کوره مقصد برای بازگشت؟", use_container_width=True):
            quick_prompt = "این سرباره برای بازگشت به کدام کوره (LF، EAF، BOF، زینتر/BF، سیمان یا القایی) مناسب‌تر است، چه افزودنی و آماده‌سازی فیزیکی نیاز دارد و کدام کوره‌ها رد می‌شوند؟"
    with b3:
        if st.button("استاندارد فلوراید و بتن سبز؟", use_container_width=True):
            quick_prompt = "بر اساس استانداردهای پایگاه دانش، وضعیت ریسک شستشوی فلوراید (CaF2) و شرایط استفاده از این سرباره در بتن سبز و خودترمیم‌شونده چگونه است؟"
    with b4:
        if st.button("پاک کردن تاریخچه گفت‌وگو", use_container_width=True):
            st.session_state.chat_history = [st.session_state.chat_history[0]]
            st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("rag_sources"):
                with st.expander(f"منابع بازیابی‌شده از پایگاه دانش ({len(msg['rag_sources'])} منبع)"):
                    for src in msg["rag_sources"]:
                        st.markdown(
                            f"**{src['source_file']}** — *{src['section']}* (امتیاز شباهت: `{src['score']}`)"
                        )
                        st.caption(src["text"])
            if msg.get("meta"):
                if msg["meta"]["mode"] == "gemini_agent":
                    st.caption(f"حالت آنلاین | پاسخ مستند تولیدشده توسط `{msg['meta']['llm_model']}`")
                else:
                    st.caption("حالت آفلاین | پاسخ تولیدشده توسط موتور خبره محلی + RAG")
            if msg.get("warning"):
                st.warning(msg["warning"])

    user_input = st.chat_input("سؤال متالورژیکی، بازگشت به کوره یا استاندارد مورد نظر خود را بنویسید...")
    active_prompt = quick_prompt or user_input

    if active_prompt:
        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": active_prompt,
                "meta": None,
                "warning": None,
                "rag_sources": [],
            }
        )
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("در حال اجرای ابزارهای متالورژیکی، بازیابی اسناد RAG و تحلیل هوشمند..."):
                result = agent.ask(
                    prompt=active_prompt,
                    **base_comp,
                    temperature=float(temperature),
                    chat_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.chat_history[:-1]
                    ],
                    use_rag=bool(st.session_state.get("use_rag_toggle", True)),
                    rag_top_k=int(st.session_state.get("rag_top_k", 3)),
                    slag_sulfur_wt=slag_sulfur_wt,
                )

            st.markdown(result["answer"])
            rag_hits = result.get("rag_sources", [])
            if rag_hits:
                with st.expander(f"منابع بازیابی‌شده از پایگاه دانش ({len(rag_hits)} منبع)"):
                    for src in rag_hits:
                        st.markdown(
                            f"**{src['source_file']}** — *{src['section']}* (امتیاز شباهت: `{src['score']}`)"
                        )
                        st.caption(src["text"])

            if result["mode"] == "gemini_agent":
                st.caption(f"حالت آنلاین | پاسخ مستند تولیدشده توسط `{result['llm_model']}`")
            else:
                st.caption("حالت آفلاین | پاسخ تولیدشده توسط موتور خبره محلی + RAG")

            if result.get("warning"):
                st.warning(result["warning"])

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "meta": {"mode": result["mode"], "llm_model": result["llm_model"]},
                "warning": result.get("warning"),
                "rag_sources": rag_hits,
            }
        )
        if quick_prompt:
            st.rerun()


# ------------------------------------------
# تب ۶: مستندات مدل، مقایسه KFold در برابر GroupKFold و نمودارهای SHAP
# ------------------------------------------
with tab6:
    st.subheader("مستندات فنی، اعتبارسنجی GroupKFold و تفسیرپذیری فیزیکی مدل")

    meta = agent.engine.metadata or {}
    test_metrics = meta.get("test_metrics", {})
    uq_stats = meta.get("uncertainty_quantification", {})
    cv_comp = meta.get("cv_comparison", {})
    kf_best = cv_comp.get("best_model_kfold_5f", {})
    gkf_best = cv_comp.get("best_model_group_kfold_5f", {})

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("مدل منتخب", "GBR (Tuned)")
    with m2:
        val_r2 = test_metrics.get("Test_R2", "N/A")
        val_mape = test_metrics.get("MAPE_%", "N/A")
        st.metric(
            "آزمون Holdout",
            f"R² = {val_r2:.4f}" if isinstance(val_r2, (int, float)) else str(val_r2),
            f"MAPE: {val_mape:.2f}%" if isinstance(val_mape, (int, float)) else "",
        )
    with m3:
        kf_r2 = kf_best.get("R2", "N/A")
        kf_mape = kf_best.get("MAPE_%", "N/A")
        st.metric(
            "5-Fold KFold (دمایی)",
            f"R² = {kf_r2:.4f}" if isinstance(kf_r2, (int, float)) else str(kf_r2),
            f"MAPE: {kf_mape:.2f}%" if isinstance(kf_mape, (int, float)) else "",
        )
    with m4:
        gkf_r2 = gkf_best.get("R2", "N/A")
        gkf_mape = gkf_best.get("MAPE_%", "N/A")
        st.metric(
            "5-Fold GroupKFold (ترکیب جدید)",
            f"R² = {gkf_r2:.4f}" if isinstance(gkf_r2, (int, float)) else str(gkf_r2),
            f"MAPE: {gkf_mape:.2f}%" if isinstance(gkf_mape, (int, float)) else "",
        )
    with m5:
        val_cov = uq_stats.get("empirical_test_coverage_%", "N/A")
        st.metric(
            "پوشش بازه اطمینان ۹۰٪",
            f"{val_cov:.1f}%" if isinstance(val_cov, (int, float)) else str(val_cov),
        )

    if cv_comp.get("n_unique_composition_groups"):
        st.caption(
            f"تعداد گروه‌های یکتای ترکیب شیمیایی (با گرد کردن اکسیدها تا ۰.۱٪): **{cv_comp['n_unique_composition_groups']} گروه** — "
            "KFold معیار درونیابی دمایی و GroupKFold معیار سخت‌گیرانه تعمیم‌پذیری روی ترکیب‌های شیمیایی دیده‌نشده است."
        )

    comp_csv = PROJECT_ROOT / "reports" / "model_comparison.csv"
    if comp_csv.exists():
        st.markdown("---")
        st.subheader("جدول جامع مقایسه مدل‌های یادگیری ماشین (KFold و GroupKFold) در برابر Urbain و Riboud")
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("نمودارهای ارزیابی، عدم قطعیت Conformal و تفسیرپذیری SHAP")

    search_dirs = [
        PROJECT_ROOT / "reports",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "outputs",
        PROJECT_ROOT / "plots",
        PROJECT_ROOT / "figures",
    ]
    found_images: list[Path] = []
    seen_paths: set[Path] = set()
    for d in search_dirs:
        if d.exists() and d.is_dir():
            for img_path in sorted(d.glob("*.png")):
                resolved = img_path.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    found_images.append(img_path)

    if found_images:
        img_cols = st.columns(2)
        for idx, img_path in enumerate(found_images):
            with img_cols[idx % 2]:
                with st.container(border=True):
                    st.image(
                        str(img_path),
                        caption=img_path.stem.replace("_", " ").title(),
                        use_container_width=True,
                    )
    else:
        st.info("هیچ فایل نمودار `.png` یافت نشد. اسکریپت `train_model.py` را یک‌بار اجرا کنید.")

    with st.expander("متادیتای کامل مدل (JSON)"):
        st.json(meta)
