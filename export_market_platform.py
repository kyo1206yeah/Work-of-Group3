"""
出口市场洞察与决策支持平台
版本：课程项目整合版（7个分析模块）

运行方式：
    pip install -r requirements.txt
    streamlit run export_market_platform.py

数据要求（海关导出格式）：
    数据年月、商品编码、商品名称、贸易伙伴编码、贸易伙伴名称、人民币

支持多个年度 CSV / XLSX 文件同时上传；不限定商品类别。
注意：
    - 2026年若为未完结年份，月度趋势和同比解释应注意期间可比性。
    - 不出现的月份暂不自动填零用于预测；避免将缺失数据误判为零出口。
    - 疑似汇总行仅提示，不应未经核实自动排除。
    - 聚类与预测属于探索性分析，不能解释为因果或确定性市场建议。
"""

import html
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from openai import OpenAI
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

pio.templates.default = "plotly"

st.set_page_config(
    page_title="出口市场趋势与机会诊断平台",
    page_icon="🌏",
    layout="wide",
)

REQUIRED = ["数据年月", "商品编码", "商品名称", "贸易伙伴编码", "贸易伙伴名称", "人民币"]

st.title("🌏 中国海关商品出口市场趋势与机会诊断平台")
st.caption("原型版本：基于海关月度出口数据进行市场结构分析。所有指标由程序计算；AI解读模块可在后续版本接入。")

REQUIRED = ["数据年月", "商品编码", "商品名称", "贸易伙伴编码", "贸易伙伴名称", "人民币"]
AGGREGATE_PATTERN = r"合计|总计|全部|全球|世界"
PRODUCT_LABEL = "所选商品"


# =========================================================
# 通用工具
# =========================================================

def format_export_amount(value: float) -> str:
    """把元金额格式化为 亿元 / 万元 / 元。"""
    value = float(value)
    if abs(value) >= 100_000_000:
        return f"{value / 100_000_000:,.0f} 亿元"
    if abs(value) >= 10_000:
        return f"{value / 10_000:,.0f} 万元"
    return f"{value:,.0f} 元"


def to_period_month(series: pd.Series) -> pd.Series:
    """统一把月份列转成月末 timestamp（Period('M') → Timestamp）。"""
    return pd.to_datetime(series, errors="coerce").dt.to_period("M").dt.to_timestamp()


def read_one_file(uploaded_file) -> pd.DataFrame:
    """读取单个上传文件，全部按字符串读。"""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw), dtype=str)
    for enc in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw), dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), dtype=str, encoding_errors="replace")


def calc_concentration(values: pd.Series, scale: str = "ratio") -> dict:
    """
    计算集中度指标。
    scale="ratio"   → HHI 为比例平方（0–1），CR 为小数
    scale="percent" → HHI 为百分数平方（0–10000），CR 为百分数
    """
    total = values.sum()
    if total <= 0:
        return {"hhi": np.nan, "cr1": np.nan, "cr3": np.nan, "effective": np.nan}
    share = values / total
    hhi = float((share ** 2).sum())
    return {
        "hhi": hhi if scale == "ratio" else hhi * 10_000,
        "cr1": float(share.nlargest(1).sum()),
        "cr3": float(share.nlargest(3).sum()),
        "effective": 1 / hhi if hhi > 0 else np.nan,
    }


def calc_cv(series: pd.Series) -> float:
    """月度波动系数 = std / mean（mean<=0 返回 nan）。"""
    mean = series.mean()
    return float(series.std(ddof=0) / mean) if mean > 0 else np.nan


def monthly_export_series(df: pd.DataFrame) -> pd.Series:
    """按月份汇总出口额，返回以 Timestamp 为索引的 Series。"""
    s = df.groupby("月份")["人民币"].sum().sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def ensure_full_months(series: pd.Series) -> tuple[pd.Series, pd.DatetimeIndex]:
    """把月度序列补齐到连续月份，返回 (补齐后的序列, 缺失月份索引)。"""
    full = pd.date_range(series.index.min(), series.index.max(), freq="MS")
    missing = full.difference(series.index)
    return series.reindex(full), missing


def last_12_vs_previous_12(monthly: pd.Series) -> dict:
    """
    计算最近12个月 vs 此前12个月的同比。
    返回 dict：recent_total / previous_total / growth / recent_months / previous_months / complete
    """
    latest = monthly.index.max()
    recent = pd.date_range(latest - pd.DateOffset(months=11), latest, freq="MS")
    prev_end = recent[0] - pd.DateOffset(months=1)
    prev = pd.date_range(prev_end - pd.DateOffset(months=11), prev_end, freq="MS")
    complete = set(recent).issubset(monthly.index) and set(prev).issubset(monthly.index)
    if not complete:
        return {"complete": False, "recent_months": recent, "previous_months": prev}
    recent_total = float(monthly.reindex(recent).sum())
    prev_total = float(monthly.reindex(prev).sum())
    growth = (recent_total - prev_total) / prev_total * 100 if prev_total > 0 else None
    return {
        "complete": True,
        "recent_months": recent,
        "previous_months": prev,
        "recent_total": recent_total,
        "previous_total": prev_total,
        "growth": growth,
    }


# =========================================================
# 数据加载与清洗
# =========================================================

def load_and_clean(uploaded_files, exclude_aggregates: bool):
    """读取所有文件、合并、清洗，返回 (raw_df, df, qa_dict)。"""
    data_list = []
    for f in uploaded_files:
        tmp = read_one_file(f)
        tmp.columns = [str(c).strip() for c in tmp.columns]
        if "贸易伙伴名称" not in tmp.columns and "贸易伙伴名" in tmp.columns:
            tmp = tmp.rename(columns={"贸易伙伴名": "贸易伙伴名称"})
        missing = [c for c in REQUIRED if c not in tmp.columns]
        if missing:
            st.error(f"文件 {f.name} 缺少字段：{missing}，已跳过。")
            continue
        data_list.append(tmp)

    if not data_list:
        st.error("没有可用的数据文件（全部缺少必需字段）。")
        st.stop()

    raw_df = pd.concat(data_list, ignore_index=True)
    exact_duplicate_count = int(raw_df.duplicated().sum())

    st.success(f"已成功读取 {len(data_list)} 个文件，合并后共 {len(raw_df):,} 条原始记录。")
    if exact_duplicate_count > 0:
        st.warning(
            f"检测到 {exact_duplicate_count:,} 条完全重复记录。系统暂不自动删除，"
            "请在数据质量页面核查是否为重复导出或真实拆分记录。"
        )

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    df = raw_df[REQUIRED].copy()
    for col in ["数据年月", "商品编码", "商品名称", "贸易伙伴编码", "贸易伙伴名称"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["数据年月"] = df["数据年月"].str.replace(r"\.0$", "", regex=True)
    df["月份"] = pd.to_datetime(df["数据年月"], format="%Y%m", errors="coerce")
    df["人民币"] = pd.to_numeric(
        df["人民币"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("，", "", regex=False)
        .str.replace("¥", "", regex=False)
        .str.replace("￥", "", regex=False)
        .str.strip(),
        errors="coerce",
    )
    df["商品编码"] = df["商品编码"].str.replace(r"\.0$", "", regex=True)
    df["贸易伙伴编码"] = df["贸易伙伴编码"].str.replace(r"\.0$", "", regex=True)

    qa = {
        "invalid_month": int(df["月份"].isna().sum()),
        "invalid_amount": int(df["人民币"].isna().sum()),
        "blank_partner": int((df["贸易伙伴名称"] == "").sum()),
    }

    aggregate_mask = df["贸易伙伴名称"].str.contains(AGGREGATE_PATTERN, regex=True, na=False)
    qa["aggregate_rows"] = int(aggregate_mask.sum())
    if exclude_aggregates:
        df = df.loc[~aggregate_mask].copy()

    df = df.dropna(subset=["月份", "人民币"])
    df = df[df["贸易伙伴名称"] != ""].copy()
    if df.empty:
        st.error("清洗后没有可分析的记录，请检查日期、金额及贸易伙伴字段。")
        st.stop()

    qa["aggregate_mask"] = aggregate_mask
    return raw_df, df, qa


# =========================================================
# 市场诊断核心函数（tab4 使用）
# =========================================================

def build_trade_diagnostics(source_df: pd.DataFrame):
    """计算最近12个月 vs 此前12个月的增长贡献、广度、集中度、四象限。"""
    data = source_df.copy()
    data["月份"] = pd.to_datetime(data["月份"], errors="coerce")
    data["人民币"] = pd.to_numeric(data["人民币"], errors="coerce")
    data = data.dropna(subset=["月份", "人民币"]).copy()
    data["月份期间"] = data["月份"].dt.to_period("M")

    data["贸易伙伴编码"] = data.get("贸易伙伴编码", "").fillna("").astype(str)
    data["贸易伙伴名称"] = data.get("贸易伙伴名称", "未知市场").fillna("未知市场").astype(str)
    if data.empty:
        return None

    latest = data["月份期间"].max()
    recent_periods = pd.period_range(end=latest, periods=12, freq="M")
    previous_periods = pd.period_range(end=latest - 12, periods=12, freq="M")
    all_periods = previous_periods.append(recent_periods)
    missing_periods = [str(p) for p in all_periods if p not in set(data["月份期间"].unique())]

    group_cols = ["贸易伙伴编码", "贸易伙伴名称"]
    market_monthly = data.groupby(group_cols + ["月份期间"], as_index=False)["人民币"].sum()
    pivot = market_monthly.pivot_table(
        index=group_cols, columns="月份期间", values="人民币", aggfunc="sum", fill_value=0
    )
    recent_pivot = pivot.reindex(columns=recent_periods, fill_value=0)
    recent_export = recent_pivot.sum(axis=1)
    recent_total = float(recent_export.sum())

    concentration = {
        "recent_total": recent_total,
        "recent_period_label": f"{recent_periods[0]} 至 {recent_periods[-1]}",
    }
    if recent_total > 0:
        c = calc_concentration(recent_export, scale="ratio")
        concentration.update({
            "recent_hhi": c["hhi"], "recent_cr1": c["cr1"],
            "recent_cr3": c["cr3"], "effective_markets": c["effective"],
        })
    else:
        concentration.update({"recent_hhi": np.nan, "recent_cr1": np.nan,
                              "recent_cr3": np.nan, "effective_markets": np.nan})

    growth_available = len(missing_periods) == 0
    growth_breadth = None
    growth_median = scale_median = np.nan

    if not growth_available:
        market_table = recent_pivot.reset_index()
        market_table["目的地"] = market_table["贸易伙伴名称"]
        market_table["市场类型"] = "数据不足"
        return {
            "market_table": market_table, "concentration": concentration,
            "growth_breadth": growth_breadth, "growth_available": False,
            "missing_periods": missing_periods,
            "growth_median": growth_median, "scale_median": scale_median,
        }

    pivot_24 = market_monthly.pivot_table(
        index=group_cols, columns="月份期间", values="人民币", aggfunc="sum", fill_value=0
    ).reindex(columns=all_periods, fill_value=0)
    previous_export = pivot_24[previous_periods].sum(axis=1)
    recent_export_24 = pivot_24[recent_periods].sum(axis=1)
    prev_total = float(previous_export.sum())
    recent_total_24 = float(recent_export_24.sum())
    total_change = recent_total_24 - prev_total

    market_table = pd.DataFrame({
        "此前12个月出口额": previous_export,
        "最近12个月出口额": recent_export_24,
    })
    market_table["出口额变化"] = market_table["最近12个月出口额"] - market_table["此前12个月出口额"]
    market_table["同比增长率"] = np.where(
        market_table["此前12个月出口额"] > 0,
        market_table["出口额变化"] / market_table["此前12个月出口额"],
        np.nan,
    )
    market_table["增长贡献率"] = (
        market_table["出口额变化"] / total_change if not np.isclose(total_change, 0) else np.nan
    )
    market_table["最近12个月市场份额"] = (
        market_table["最近12个月出口额"] / recent_total_24 if recent_total_24 > 0 else np.nan
    )
    market_table["月度波动系数"] = (
        pivot_24[recent_periods].std(axis=1, ddof=0)
        / pivot_24[recent_periods].mean(axis=1).replace(0, np.nan)
    )

    existing = market_table[market_table["此前12个月出口额"] > 0]
    pos = int((existing["出口额变化"] > 0).sum())
    neg = int((existing["出口额变化"] < 0).sum())
    flat = int((existing["出口额变化"] == 0).sum())
    valid = len(existing)
    growth_breadth = {
        "positive_count": pos, "negative_count": neg, "unchanged_count": flat,
        "valid_count": valid,
        "positive_ratio": pos / valid if valid > 0 else np.nan,
        "new_market_count": int(((market_table["此前12个月出口额"] == 0)
                                 & (market_table["最近12个月出口额"] > 0)).sum()),
        "total_growth_rate": total_change / prev_total if prev_total > 0 else np.nan,
        "total_change": total_change,
    }

    eligible = market_table[
        market_table["同比增长率"].notna() & (market_table["最近12个月出口额"] > 0)
    ].copy()
    if not eligible.empty:
        growth_median = eligible["同比增长率"].median()
        scale_median = eligible["最近12个月出口额"].median()

        def classify(row):
            high_g = row["同比增长率"] >= growth_median
            high_s = row["最近12个月出口额"] >= scale_median
            if high_g and high_s: return "重点市场"
            if not high_g and high_s: return "成熟市场"
            if high_g and not high_s: return "潜力市场"
            return "观察市场"

        market_table["市场类型"] = market_table.apply(classify, axis=1)
    else:
        market_table["市场类型"] = "暂无法分类"

    new_mask = (market_table["此前12个月出口额"] == 0) & (market_table["最近12个月出口额"] > 0)
    market_table.loc[new_mask, "市场类型"] = "新增市场"

    market_table = market_table.reset_index()
    market_table["目的地"] = market_table["贸易伙伴名称"]
    market_table = market_table.sort_values("最近12个月出口额", ascending=False)

    if prev_total > 0:
        c = calc_concentration(previous_export, scale="ratio")
        concentration.update({"previous_hhi": c["hhi"], "previous_cr1": c["cr1"], "previous_cr3": c["cr3"]})
    else:
        concentration.update({"previous_hhi": np.nan, "previous_cr1": np.nan, "previous_cr3": np.nan})

    return {
        "market_table": market_table, "concentration": concentration,
        "growth_breadth": growth_breadth, "growth_available": True,
        "missing_periods": missing_periods,
        "growth_median": growth_median, "scale_median": scale_median,
    }


# =========================================================
# 侧栏：文件上传 + 参数
# =========================================================

with st.sidebar:
    st.header("数据与参数")
    uploaded_files = st.file_uploader(
        "上传海关导出文件（CSV / XLSX，可多选）",
        type=["csv", "xlsx", "xls"], accept_multiple_files=True, key="data_files",
    )
    st.markdown("---")
    st.markdown("**预期字段**")
    st.caption("数据年月、商品编码、商品名称、贸易伙伴编码、贸易伙伴名称、人民币")
    st.caption("请尽量保留原始表头；金额应为人民币数值。")

if not uploaded_files:
    st.info("请先上传至少一个年度数据文件。无需手动清洗或修改表头。")
    st.markdown("""
    ### 当前版本包含
    - **市场总览**：出口规模、月度变化、主要目的地市场及数据范围概览
    - **数据质量检查**：数据完整性、字段有效性、重复记录及统计口径核查
    - **出口市场表现**：月度出口趋势、目的地市场排名与份额、市场对比分析
    - **市场机会与细分**：市场增长与贡献分析、市场集中度（HHI）、K-means 市场聚类及细分画像
    - **出口趋势预测**：季节性朴素预测、Holt-Winters 指数平滑、线性回归与随机森林模型对比
    - **AI 智能诊断**：结合出口数据，对市场表现、潜在机会及风险进行智能分析
    - **综合报告**：汇总核心分析结果，支持报告生成与下载
    """)
    st.stop()

with st.sidebar:
    exclude_aggregates = st.checkbox("排除疑似汇总行（仅在确认其为汇总记录后勾选）", value=False)

# =========================================================
# 加载数据
# =========================================================

raw_df, df, qa = load_and_clean(uploaded_files, exclude_aggregates)
aggregate_mask = qa["aggregate_mask"]
if aggregate_mask.any():
    with st.sidebar:
        st.caption(f"检测到 {int(aggregate_mask.sum())} 行疑似汇总记录。请结合原始网站口径确认。")

# 侧栏常驻数据状态提示：提示风险，不替代完整的数据质量检查。
with st.sidebar:
    st.markdown("---")
    st.markdown("**数据状态**")
    quality_issues = []
    for key, label in [("invalid_month", "无法识别的月份"), ("invalid_amount", "无法转换的出口额"),
                       ("blank_partner", "贸易伙伴名称为空"), ("aggregate_rows", "疑似汇总行")]:
        count = int(qa.get(key, 0) or 0)
        if count:
            quality_issues.append(f"{label}：{count}条")
    if quality_issues:
        st.warning("发现需核查的数据项\n\n" + "\n".join(quality_issues))
    else:
        st.success("基础字段检查未发现明显异常")
    st.caption("详细检查结果请查看“数据质量”页面。")

# 商品选择
products = df[["商品编码", "商品名称"]].drop_duplicates().sort_values(["商品编码", "商品名称"])
if len(products) > 1:
    labels = {f'{r["商品编码"]} — {r["商品名称"]}': (r["商品编码"], r["商品名称"]) for _, r in products.iterrows()}
    chosen_label = st.sidebar.selectbox("选择商品", list(labels.keys()))
    chosen_code, chosen_name = labels[chosen_label]
    df = df[df["商品编码"] == chosen_code]
else:
    chosen_code = products.iloc[0]["商品编码"]
    chosen_name = products.iloc[0]["商品名称"]

PRODUCT_LABEL = f"{chosen_code} — {chosen_name}"

months = sorted(df["月份"].dropna().unique())
if not months:
    st.error("没有识别到有效月份。请确认“数据年月”格式类似 202501。")
    st.stop()

month_labels = [pd.Timestamp(m).strftime("%Y-%m") for m in months]
with st.sidebar:
    selected_range = st.select_slider(
        "分析月份范围", options=month_labels,
        value=(month_labels[0], month_labels[-1]),
    )
    top_n = st.slider("展示目的地数量", min_value=5, max_value=30, value=10, step=5)

start_month = pd.Timestamp(selected_range[0])
end_month = pd.Timestamp(selected_range[1])
period_df = df[(df["月份"] >= start_month) & (df["月份"] <= end_month)].copy()
if period_df.empty:
    st.warning("所选月份范围内没有数据。")
    st.stop()

# 重复业务键检查
duplicate_mask = period_df.duplicated(
    subset=["月份", "商品编码", "贸易伙伴编码", "贸易伙伴名称"], keep=False
)
duplicate_rows = int(duplicate_mask.sum())

# 基础汇总
monthly = period_df.groupby("月份", as_index=False)["人民币"].sum().sort_values("月份")
market = (
    period_df.groupby(["贸易伙伴编码", "贸易伙伴名称"], as_index=False)["人民币"].sum()
    .sort_values("人民币", ascending=False)
)
total_value = float(market["人民币"].sum())
market["市场份额(%)"] = market["人民币"] / total_value * 100 if total_value else 0.0
market["累计市场份额(%)"] = market["市场份额(%)"].cumsum()
hhi = float((market["市场份额(%)"] ** 2).sum())

months_count = int(period_df["月份"].nunique())
partners_count = int(period_df["贸易伙伴名称"].nunique())
records_count = len(period_df)

st.subheader(f"分析对象：{chosen_code} — {chosen_name}")
st.caption(f"数据范围：{selected_range[0]} 至 {selected_range[1]}｜有效记录：{records_count:,} 行")

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "市场总览", "数据质量", "出口市场表现", "市场机会与细分",
    "出口趋势预测", "AI智能诊断", "综合报告",
])




# =========================================================
# Tab 0：市场总览（新增）
# =========================================================
# =========================================================
# Tab 1：出口趋势
# =========================================================

def render_tab_trend(monthly: pd.DataFrame, months_count: int):
    st.markdown("#### 月度出口额")
    fig = px.line(monthly, x="月份", y="人民币", markers=True,
                  labels={"月份": "月份", "人民币": "出口额（人民币）"},
                  title="月度出口额趋势")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    show = monthly.copy()
    show["月份"] = show["月份"].dt.strftime("%Y-%m")
    show["人民币"] = show["人民币"].round(2)
    st.dataframe(
        show.rename(columns={"人民币": "出口额（人民币）"}),
        column_config={"出口额（人民币）": st.column_config.NumberColumn(format="%,.2f")},
        use_container_width=True, hide_index=True,
    )
    st.download_button(
        "下载月度出口汇总 CSV",
        data=show.to_csv(index=False).encode("utf-8-sig"),
        file_name="monthly_export_summary.csv", mime="text/csv",
    )
    if months_count < 36:
        st.warning("当前数据不足 36 个月，暂不建议将月度趋势直接用于可靠的季节性判断。"
                   "建议补充至少 3 年的连续月度数据，以便更充分地观察年度周期特征。")


# =========================================================
# Tab 2：目的地市场
# =========================================================

def render_tab_market(market: pd.DataFrame, top_n: int):
    st.markdown("#### 目的地市场排名")
    top = market.head(top_n).sort_values("人民币", ascending=True)
    fig = px.bar(top, x="人民币", y="贸易伙伴名称", orientation="h",
                 labels={"人民币": "出口额（人民币）", "贸易伙伴名称": "国家/地区"},
                 title=f"出口额排名前 {min(top_n, len(market))} 的目的地",
                 hover_data={"市场份额(%)": ":.2f"})
    st.plotly_chart(fig, use_container_width=True)

    show = market.copy()
    for col in ["人民币", "市场份额(%)", "累计市场份额(%)"]:
        show[col] = show[col].round(2 if col == "人民币" else 3)
    st.dataframe(
        show.rename(columns={"贸易伙伴名称": "国家/地区", "人民币": "出口额（人民币）"}),
        column_config={"出口额（人民币）": st.column_config.NumberColumn(format="%,.2f")},
        use_container_width=True, hide_index=True,
    )
    st.download_button(
        "下载目的地市场汇总 CSV",
        data=show.to_csv(index=False).encode("utf-8-sig"),
        file_name="destination_market_summary.csv", mime="text/csv",
    )


# =========================================================
# Tab 3：市场对比
# =========================================================

def render_tab_compare(period_df: pd.DataFrame, market: pd.DataFrame):
    st.markdown("#### 选择目的地，比较月度变化")
    names = sorted(period_df["贸易伙伴名称"].dropna().unique().tolist())
    defaults = market.head(min(5, len(market)))["贸易伙伴名称"].tolist()
    chosen = st.multiselect("选择要比较的国家/地区", options=names, default=defaults)
    if not chosen:
        st.info("请选择至少一个国家/地区。")
        return

    comp = (period_df[period_df["贸易伙伴名称"].isin(chosen)]
            .groupby(["月份", "贸易伙伴名称"], as_index=False)["人民币"].sum())
    fig = px.line(comp, x="月份", y="人民币", color="贸易伙伴名称", markers=True,
                  labels={"月份": "月份", "人民币": "出口额（人民币）", "贸易伙伴名称": "国家/地区"},
                  title="不同目的地的月度出口额对比")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 所选市场指标对比")
    total = period_df["人民币"].sum()
    summary = comp.groupby("贸易伙伴名称").agg(
        累计出口额=("人民币", "sum"),
        月均出口额=("人民币", "mean"),
        月度最高出口额=("人民币", "max"),
    ).reset_index()
    summary["市场份额(%)"] = summary["累计出口额"] / total * 100 if total else 0
    summary = summary.sort_values("累计出口额", ascending=False)

    show = summary.copy()
    for col in ["累计出口额", "月均出口额", "月度最高出口额", "市场份额(%)"]:
        show[col] = show[col].round(2)
    st.dataframe(
        show.rename(columns={
            "贸易伙伴名称": "国家/地区",
            "累计出口额": "累计出口额（人民币）",
            "月均出口额": "月均出口额（人民币）",
            "月度最高出口额": "月度最高出口额（人民币）",
        }),
        column_config={
            "累计出口额（人民币）": st.column_config.NumberColumn(format="%,.2f"),
            "月均出口额（人民币）": st.column_config.NumberColumn(format="%,.2f"),
            "月度最高出口额（人民币）": st.column_config.NumberColumn(format="%,.2f"),
            "市场份额(%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
        use_container_width=True, hide_index=True,
    )


# =========================================================
# Tab 4：机会诊断
# =========================================================

def build_first_last_change(period_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """首末月变化 + 月度波动系数，返回 (diag, hhi_trend)。"""
    partner_month = (period_df.groupby(["月份", "贸易伙伴编码", "贸易伙伴名称"], as_index=False)["人民币"].sum()
                     .sort_values("月份"))
    pivot = partner_month.pivot_table(index="月份", columns="贸易伙伴编码",
                                       values="人民币", aggfunc="sum", fill_value=0).sort_index()

    diag = period_df.groupby("贸易伙伴编码", as_index=False).agg(
        贸易伙伴名称=("贸易伙伴名称", "first"),
        区间出口额=("人民币", "sum"),
    )
    total = diag["区间出口额"].sum()
    diag["区间市场份额(%)"] = diag["区间出口额"] / total * 100 if total > 0 else 0

    if len(pivot.index) >= 2:
        first, last = pivot.index[0], pivot.index[-1]
        diag["首月出口额"] = diag["贸易伙伴编码"].map(pivot.iloc[0]).fillna(0)
        diag["末月出口额"] = diag["贸易伙伴编码"].map(pivot.iloc[-1]).fillna(0)
        diag["首末月变化额"] = diag["末月出口额"] - diag["首月出口额"]
        diag["首末月变化率(%)"] = diag.apply(
            lambda r: (r["末月出口额"] / r["首月出口额"] - 1) * 100 if r["首月出口额"] > 0 else np.nan,
            axis=1,
        )
        cv = pivot.std(axis=0, ddof=1) / pivot.mean(axis=0).replace(0, np.nan)
        diag["月度波动系数"] = diag["贸易伙伴编码"].map(cv.to_dict())
    else:
        for col in ["首月出口额", "末月出口额", "首末月变化额", "首末月变化率(%)", "月度波动系数"]:
            diag[col] = np.nan

    hhi_rows = []
    for month, group in partner_month.groupby("月份"):
        values = group.groupby("贸易伙伴编码")["人民币"].sum()
        total_m = values.sum()
        hhi_rows.append({"月份": month, "HHI": float((values / total_m * 100).pow(2).sum()) if total_m > 0 else 0})
    hhi_trend = pd.DataFrame(hhi_rows)

    return diag, hhi_trend, pivot


def render_tab_opportunity(period_df: pd.DataFrame):
    st.markdown("#### 市场机会与风险诊断")
    st.caption("从市场结构、出口变化、增长贡献和市场潜力等角度，分析当前出口目的地的分布特征与变化情况。")

    diag, hhi_trend, pivot = build_first_last_change(period_df)
    trade_diag = build_trade_diagnostics(period_df)

    top5_share = diag.nlargest(min(5, len(diag)), "区间出口额")["区间市场份额(%)"].sum()
    total_export = diag["区间出口额"].sum()
    hhi_value = float((diag["区间市场份额(%)"] ** 2).sum()) if total_export > 0 else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("目的地数量", f"{diag['贸易伙伴名称'].nunique():,}")
    c2.metric("前五大市场份额", f"{top5_share:.2f}%")
    c3.metric("区间市场集中度 HHI", f"{hhi_value:,.0f}")

    # ---- 01 市场结构与集中度 ----
    st.markdown("### 01 市场结构与集中度")
    st.markdown("##### 各月目的地市场集中度变化")
    if not hhi_trend.empty:
        plot = hhi_trend.copy()
        plot["月份"] = plot["月份"].dt.strftime("%Y-%m")
        fig = px.line(plot, x="月份", y="HHI", markers=True,
                      title="各月目的地市场集中度变化",
                      labels={"月份": "月份", "HHI": "市场集中度 HHI"})
        st.plotly_chart(fig, use_container_width=True)
    st.caption("HHI 越高，说明出口额越集中于少数目的地。该指标仅描述市场结构，不能单独证明市场风险。")

    st.markdown("##### 最近12个月市场集中度")
    conc = trade_diag["concentration"]
    c1, c2, c3 = st.columns(3)
    c1.metric("最近12个月 CR1", f"{conc['recent_cr1'] * 100:.2f}%")
    c2.metric("最近12个月 CR3", f"{conc['recent_cr3'] * 100:.2f}%")
    c3.metric("有效市场数量", f"{conc['effective_markets']:.1f}")
    if trade_diag["growth_available"]:
        st.caption(
            f"最近12个月 HHI：{conc['recent_hhi']:.4f}；"
            f"此前12个月 HHI：{conc['previous_hhi']:.4f}。"
            "以上两个 HHI 均采用市场份额比例平方口径，与顶部区间 HHI 的百分数平方口径不同。"
        )
    else:
        st.info("当前数据未覆盖完整的连续24个月，暂时无法比较此前12个月与最近12个月的市场集中度。")

    # ---- 02 市场规模与出口变化 ----
    st.markdown("### 02 市场规模与出口变化")
    st.markdown("##### 首末月出口变化筛查")
    if len(pivot.index) >= 2:
        first_label = pd.Timestamp(pivot.index[0]).strftime("%Y-%m")
        last_label = pd.Timestamp(pivot.index[-1]).strftime("%Y-%m")
        st.write(f"比较时间：{first_label} 至 {last_label}")
        valid = diag.dropna(subset=["首末月变化率(%)"]).copy()
        if valid.empty:
            st.info("没有首月出口额大于零的目的地，因此无法计算首末月变化率。")
        else:
            left, right = st.columns(2)
            with left:
                st.markdown("**首末月变化率较高的市场**")
                inc = valid.sort_values("首末月变化率(%)", ascending=False).head(10)
                st.dataframe(
                    inc[["贸易伙伴名称", "首月出口额", "末月出口额", "首末月变化率(%)"]].round(2),
                    column_config={
                        "首月出口额": st.column_config.NumberColumn(format="%,.2f"),
                        "末月出口额": st.column_config.NumberColumn(format="%,.2f"),
                        "首末月变化率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                    use_container_width=True, hide_index=True,
                )
            with right:
                st.markdown("**首末月变化率较低的市场**")
                dec = valid.sort_values("首末月变化率(%)", ascending=True).head(10)
                st.dataframe(
                    dec[["贸易伙伴名称", "首月出口额", "末月出口额", "首末月变化率(%)"]].round(2),
                    column_config={
                        "首月出口额": st.column_config.NumberColumn(format="%,.2f"),
                        "末月出口额": st.column_config.NumberColumn(format="%,.2f"),
                        "首末月变化率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                    use_container_width=True, hide_index=True,
                )
    else:
        st.info("当前筛选范围不足两个不同月份，无法计算首末月变化。")
    st.caption("注意：首末月变化率不是同比增长率，也不能直接解释为长期增长趋势。")

    st.markdown("##### 市场规模与月度波动")
    st.caption("月度波动系数 = 月度出口额标准差 / 月度出口额均值。均值接近零或零值较多时，应谨慎解释。")
    show_diag = diag.sort_values("区间出口额", ascending=False).copy()
    st.dataframe(
        show_diag,
        column_config={
            "区间出口额": st.column_config.NumberColumn(format="%,.2f"),
            "区间市场份额(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "首月出口额": st.column_config.NumberColumn(format="%,.2f"),
            "末月出口额": st.column_config.NumberColumn(format="%,.2f"),
            "首末月变化额": st.column_config.NumberColumn(format="%,.2f"),
            "首末月变化率(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "月度波动系数": st.column_config.NumberColumn(format="%.3f"),
        },
        use_container_width=True, hide_index=True,
    )

    st.markdown("##### 市场规模与首末月变化")
    if len(pivot.index) >= 2:
        scatter = diag.dropna(subset=["首末月变化率(%)"]).copy()
        if not scatter.empty:
            fig = px.scatter(
                scatter, x="区间出口额", y="首末月变化率(%)", size="区间市场份额(%)",
                hover_name="贸易伙伴名称", title="目的地市场规模与首末月变化",
                labels={"区间出口额": "区间出口额（人民币）",
                        "首末月变化率(%)": "首末月变化率（%）",
                        "区间市场份额(%)": "市场份额（%）"},
            )
            fig.update_yaxes(range=[-110, 350])
            fig.add_hline(y=300, line_dash="dash", line_color="red", line_width=2,
                          annotation_text="极值参考线（300%）", annotation_position="top right",
                          annotation_font_color="red")
            st.plotly_chart(fig, use_container_width=True)

    # ---- 03 市场增长与机会诊断 ----
    st.divider()
    st.markdown("### 03 市场增长与机会诊断")
    st.caption("比较最近12个月与此前12个月的出口表现，识别市场增长来源、增长广度及不同规模市场的变化特征。")

    if not trade_diag["growth_available"]:
        st.warning("当前数据未覆盖完整的连续24个月，暂时无法进行同比增长、增长贡献和四象限分析。")
    else:
        growth_table = trade_diag["market_table"].copy()
        gb = trade_diag["growth_breadth"]
        st.caption(f"最近12个月：{trade_diag['concentration']['recent_period_label']}；增长率比较基准为此前连续12个月。")

        st.markdown("##### 整体增长与市场增长广度")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("整体出口同比", f"{gb['total_growth_rate']:.2%}" if pd.notna(gb["total_growth_rate"]) else "暂不可计算")
        c2.metric("增长市场数量", f"{gb['positive_count']} 个")
        c3.metric("增长市场占比", f"{gb['positive_ratio']:.2%}" if pd.notna(gb["positive_ratio"]) else "暂不可计算")
        c4.metric("新增市场数量", f"{gb['new_market_count']} 个")
        st.caption(f"存量市场共 {gb['valid_count']} 个：其中增长 {gb['positive_count']} 个，"
                   f"下降 {gb['negative_count']} 个，持平 {gb['unchanged_count']} 个。")

        st.markdown("##### 各目的地市场增长贡献")
        st.caption("增长贡献率 = 单个市场出口额变化 / 整体出口额变化。"
                   "贡献率可能为负数，也可能超过100%，反映不同市场对整体出口额变化的贡献方向和相对大小。")
        contrib = growth_table.sort_values("增长贡献率", ascending=False, na_position="last").copy()
        contrib["同比增长率(%)"] = contrib["同比增长率"] * 100
        contrib["增长贡献率(%)"] = contrib["增长贡献率"] * 100
        contrib["最近12个月市场份额(%)"] = contrib["最近12个月市场份额"] * 100
        st.dataframe(
            contrib[["目的地", "此前12个月出口额", "最近12个月出口额",
                     "同比增长率(%)", "增长贡献率(%)", "最近12个月市场份额(%)", "市场类型"]],
            column_config={
                "此前12个月出口额": st.column_config.NumberColumn(format="%,.2f"),
                "最近12个月出口额": st.column_config.NumberColumn(format="%,.2f"),
                "同比增长率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                "增长贡献率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                "最近12个月市场份额(%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
            use_container_width=True, hide_index=True,
        )

        st.markdown("##### 目的地市场四象限分析")
        st.caption("以市场同比增长率和最近12个月出口额的中位数为界，划分重点市场、成熟市场、潜力市场和观察市场。"
                   "新增市场因此前12个月出口额为零，不计算同比增长率，单独标记。")
        quad = growth_table[growth_table["同比增长率"].notna() & (growth_table["最近12个月出口额"] > 0)].copy()
        if not quad.empty:
            gm = trade_diag["growth_median"]
            sm = trade_diag["scale_median"]
            fig = px.scatter(
                quad, x="同比增长率", y="最近12个月出口额", color="市场类型",
                size="最近12个月市场份额", hover_name="目的地",
                title="目的地市场规模与同比增长率四象限分析",
                hover_data={"此前12个月出口额": ":,.0f", "最近12个月出口额": ":,.0f",
                            "同比增长率": ":.1%", "最近12个月市场份额": ":.1%"},
                labels={"同比增长率": "同比增长率", "最近12个月出口额": "最近12个月出口额（人民币）",
                        "市场类型": "市场类型", "最近12个月市场份额": "市场份额"},
            )
            fig.update_xaxes(range=[-0.5, 2.5], tickformat=".0%")
            fig.add_vline(x=gm, line_dash="dash", line_color="gray")
            fig.add_hline(y=sm, line_dash="dash", line_color="gray")
            fig.add_vline(x=2.0, line_dash="dash", line_color="red", line_width=2,
                          annotation_text="极值参考线（200%）", annotation_position="top right",
                          annotation_font_color="red")
            fig.update_layout(legend_title_text="市场类型")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("当前没有满足四象限分析条件的市场。")

        st.markdown("##### 市场类型分布")
        type_summary = growth_table["市场类型"].value_counts().rename_axis("市场类型").reset_index(name="市场数量")
        st.dataframe(type_summary, use_container_width=True, hide_index=True)

    # ---- 04 综合诊断与结果输出 ----
    st.divider()
    st.markdown("### 04 综合诊断与结果输出")
    st.markdown("##### 自动生成的市场观察")
    if not diag.empty:
        leader = diag.sort_values("区间出口额", ascending=False).iloc[0]
        st.write(f"当前分析区间内，出口额最大的目的地为 **{leader['贸易伙伴名称']}**，"
                 f"出口额约为人民币 **{leader['区间出口额']:,.0f}**，"
                 f"占区间总出口额 **{leader['区间市场份额(%)']:.2f}%**。")
        st.write(f"前五大目的地合计占区间出口额的 **{top5_share:.2f}%**，区间 HHI 为 **{hhi_value:,.0f}**。")

        if trade_diag["growth_available"]:
            gb = trade_diag["growth_breadth"]
            tg = gb["total_growth_rate"]
            if pd.notna(tg):
                st.write(f"最近12个月整体出口额较此前12个月"
                         f"{'增长' if tg >= 0 else '下降'} **{abs(tg):.2%}**。")
            st.write(f"在此前12个月有出口记录的存量市场中，"
                     f"共有 **{gb['positive_count']}** 个市场增长，"
                     f"**{gb['negative_count']}** 个市场下降，"
                     f"**{gb['unchanged_count']}** 个市场持平；"
                     f"另有 **{gb['new_market_count']}** 个新增市场。")
            valid_contrib = trade_diag["market_table"].dropna(subset=["增长贡献率"])
            if not valid_contrib.empty:
                top = valid_contrib.sort_values("增长贡献率", ascending=False).iloc[0]
                st.write(f"按增长贡献率排序，贡献率最高的目的地为 **{top['目的地']}**，"
                         f"其增长贡献率为 **{top['增长贡献率']:.2%}**。")
        else:
            st.info("当前数据不足以覆盖完整的连续24个月，暂时无法生成同比增长和市场增长贡献方面的观察。")
    st.caption("以上内容由程序根据当前筛选数据计算生成，属于描述性统计结果，不代表因果判断或未来预测。")

    st.markdown("##### 分析结果下载")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("下载市场规模与变化诊断 CSV",
                           data=diag.to_csv(index=False).encode("utf-8-sig"),
                           file_name="market_diagnosis.csv", mime="text/csv",
                           key="download_market_diagnosis")
    with col2:
        if trade_diag["growth_available"]:
            st.download_button("下载市场增长与分类结果 CSV",
                               data=trade_diag["market_table"].to_csv(index=False).encode("utf-8-sig"),
                               file_name="market_growth_diagnosis.csv", mime="text/csv",
                               key="download_market_growth")
        else:
            st.button("市场增长数据不足，暂不可下载", disabled=True)


# =========================================================
# Tab 5：出口预测
# =========================================================

def fit_forecast(monthly_full: pd.Series, horizon: int) -> dict | None:
    """
    用最近12个月回测比较 季节性朴素 vs Holt-Winters，选 RMSE 更低的模型做未来预测。
    返回 dict 或 None（数据不足/异常）。
    """
    if len(monthly_full) < 36:
        return None
    try:
        train = monthly_full.iloc[:-12]
        test = monthly_full.iloc[-12:]
        naive_pred = train.iloc[-12:].values
        ets_fit = ExponentialSmoothing(
            train, trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=12, initialization_method="estimated",
        ).fit(optimized=True)
        ets_pred = ets_fit.forecast(12)

        def metrics(actual, pred):
            actual = np.asarray(actual, dtype=float)
            pred = np.asarray(pred, dtype=float)
            mae = float(np.mean(np.abs(actual - pred)))
            rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
            s = np.sum(np.abs(actual))
            wape = float(np.sum(np.abs(actual - pred)) / s * 100) if s else np.nan
            return mae, rmse, wape

        naive_mae, naive_rmse, naive_wape = metrics(test.values, naive_pred)
        ets_mae, ets_rmse, ets_wape = metrics(test.values, ets_pred.values)

        use_ets = ets_rmse <= naive_rmse
        if use_ets:
            final = ExponentialSmoothing(
                monthly_full, trend="add", damped_trend=True, seasonal="add",
                seasonal_periods=12, initialization_method="estimated",
            ).fit(optimized=True)
            future_values = final.forecast(horizon).values
            model_name = "Holt-Winters指数平滑"
        else:
            future_values = monthly_full.iloc[-12:].values[:horizon]
            model_name = "季节性朴素模型"

        future_index = pd.date_range(
            monthly_full.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
        )
        # 保留两种经典模型各自的未来预测，便于与机器学习模型统一比较。
        naive_future = monthly_full.iloc[-12:].to_numpy(dtype=float)[:horizon]
        ets_final = ExponentialSmoothing(
            monthly_full, trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=12, initialization_method="estimated",
        ).fit(optimized=True)
        ets_future = np.asarray(ets_final.forecast(horizon), dtype=float)
        return {
            "metrics_df": pd.DataFrame({
                "模型": ["季节性朴素模型", "Holt-Winters指数平滑"],
                "MAE（元）": [naive_mae, ets_mae],
                "RMSE（元）": [naive_rmse, ets_rmse],
                "WAPE(%)": [naive_wape, ets_wape],
            }),
            "test_index": test.index,
            "test_actual": test.values,
            "test_naive": naive_pred,
            "test_ets": ets_pred.values,
            "model_name": model_name,
            "future_df": pd.DataFrame({"月份": future_index, "预测出口额": future_values}),
            "future_by_model": {
                "季节性朴素模型": pd.DataFrame({"月份": future_index, "预测出口额": naive_future}),
                "Holt-Winters指数平滑": pd.DataFrame({"月份": future_index, "预测出口额": ets_future}),
            },
            "naive_rmse": naive_rmse,
            "ets_rmse": ets_rmse,
        }
    except Exception as e:
        return {"error": str(e)}


def render_tab_forecast(period_df: pd.DataFrame):
    st.subheader("出口趋势预测")
    st.markdown("基于历史月度出口数据，预测未来出口趋势，并通过历史回测比较不同模型的预测效果。")

    data = period_df.copy()
    data["人民币"] = pd.to_numeric(data["人民币"], errors="coerce")
    data = data.dropna(subset=["人民币", "月份"])
    if data.empty:
        st.warning("当前没有可用于预测的数据。")
        return

    options = ["全部市场"] + sorted(data["贸易伙伴名称"].dropna().unique().tolist())
    selected = st.selectbox("选择预测对象", options, key="forecast_market")
    if selected == "全部市场":
        sub, title = data, f"{chosen_code} — {chosen_name}整体出口额"
    else:
        sub, title = data[data["贸易伙伴名称"] == selected].copy(), f"{selected}出口额"

    monthly_raw = sub.groupby("月份")["人民币"].sum().sort_index()
    monthly_raw.index = pd.to_datetime(monthly_raw.index)
    monthly_full, missing = ensure_full_months(monthly_raw)
    if len(missing) > 0:
        st.warning(f"数据中缺少 {len(missing)} 个月份，请检查年度文件是否完整。"
                   "为避免将缺失数据误当作零出口额，当前暂不进行预测。")
        st.write("缺失月份：", missing.strftime("%Y-%m").tolist())
        return
    monthly_full.name = "出口额"

    if len(monthly_full) < 36:
        st.warning("目前有效月度数据不足36个月，建议补充历史数据后再进行预测。")
        return

    st.markdown("### 历史数据概览")
    c1, c2, c3 = st.columns(3)
    c1.metric("有效月份", f"{len(monthly_full)}个月")
    c2.metric("历史月均出口额", format_export_amount(monthly_full.mean()),
              help=f"完整数值：{monthly_full.mean():,.2f} 元")
    c3.metric("最近月份出口额", format_export_amount(monthly_full.iloc[-1]),
              help=f"完整数值：{monthly_full.iloc[-1]:,.2f} 元")

    hist = monthly_full.reset_index()
    hist.columns = ["月份", "出口额"]
    fig = px.line(hist, x="月份", y="出口额", title=f"{title}历史月度趋势", markers=True)
    fig.update_layout(xaxis_title="月份", yaxis_title="出口额（人民币）", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### 模型回测与比较")
    st.caption("采用最后12个月作为测试集，使用此前月份训练模型，比较预测值与实际值。")

    result = fit_forecast(monthly_full, horizon=6)
    if result is None:
        return
    if "error" in result:
        st.error(f"预测模型运行失败：{result['error']}")
        st.info("请检查 statsmodels 是否安装，以及历史数据是否完整。")
        return

    st.dataframe(
        result["metrics_df"],
        column_config={
            "MAE（元）": st.column_config.NumberColumn(format="%,.2f"),
            "RMSE（元）": st.column_config.NumberColumn(format="%,.2f"),
            "WAPE(%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
        use_container_width=True, hide_index=True,
    )

    backtest = pd.DataFrame({
        "月份": result["test_index"],
        "实际值": result["test_actual"],
        "季节性朴素模型": result["test_naive"],
        "Holt-Winters模型": result["test_ets"],
    })
    fig_test = px.line(backtest, x="月份", y=["实际值", "季节性朴素模型", "Holt-Winters模型"],
                       title="最近12个月预测回测")
    fig_test.update_layout(xaxis_title="月份", yaxis_title="出口额（人民币）", hovermode="x unified")
    st.plotly_chart(fig_test, use_container_width=True)

    if result["model_name"] == "Holt-Winters指数平滑":
        st.success("在本次历史回测中，Holt-Winters模型的RMSE较低。")
    else:
        st.info("在本次历史回测中，季节性朴素模型的RMSE较低。")
    st.caption("注意：回测结果只反映当前测试区间的表现，不代表未来预测一定具有相同精度。")

    st.divider()
    st.markdown("### 未来出口额预测")
    horizon = st.slider("预测未来月份数", 1, 6, 3, key="forecast_period")
    result = fit_forecast(monthly_full, horizon)  # 用选定 horizon 重新拟合
    future_df = result["future_df"]

    st.write(f"当前采用模型：**{result['model_name']}**")
    st.dataframe(
        future_df,
        column_config={"预测出口额": st.column_config.NumberColumn(format="%,.2f")},
        use_container_width=True, hide_index=True,
    )

    chart = pd.concat([
        pd.DataFrame({"月份": monthly_full.index, "出口额": monthly_full.values, "类型": "历史实际值"}),
        pd.DataFrame({"月份": future_df["月份"], "出口额": future_df["预测出口额"], "类型": "未来预测值"}),
    ], ignore_index=True)
    fig_future = px.line(chart, x="月份", y="出口额", color="类型", markers=True,
                         title=f"{title}未来{horizon}个月预测")
    fig_future.update_layout(xaxis_title="月份", yaxis_title="出口额（人民币）", hovermode="x unified")
    st.plotly_chart(fig_future, use_container_width=True)

    export = future_df.copy()
    export["预测模型"] = result["model_name"]
    st.download_button("下载预测结果 CSV",
                       data=export.to_csv(index=False, encoding="utf-8-sig"),
                       file_name="出口趋势预测结果.csv", mime="text/csv")




# =========================================================
# 新增：市场聚类与画像
# =========================================================
def build_market_cluster_features(source_df: pd.DataFrame):
    """按贸易伙伴构造规模、增长、波动和活跃度特征；隐含未出现月份按零出口处理。"""
    data = source_df.copy()
    data = data.dropna(subset=["月份", "人民币", "贸易伙伴名称"])
    if data.empty:
        return None, None, None
    data["月份"] = pd.to_datetime(data["月份"]).dt.to_period("M").dt.to_timestamp()
    start, end = data["月份"].min(), data["月份"].max()
    month_index = pd.date_range(start, end, freq="MS")
    monthly_market = data.groupby(["贸易伙伴编码", "贸易伙伴名称", "月份"])["人民币"].sum()
    pivot = monthly_market.unstack("月份", fill_value=0).reindex(columns=month_index, fill_value=0)
    if pivot.empty:
        return None, None, None

    features = pd.DataFrame(index=pivot.index)
    features["累计出口额"] = pivot.sum(axis=1)
    features["月均出口额"] = pivot.mean(axis=1)
    features["月度波动系数"] = pivot.std(axis=1, ddof=0) / pivot.mean(axis=1).replace(0, np.nan)
    features["出口活跃月份占比"] = (pivot > 0).mean(axis=1)
    features["最高月出口额"] = pivot.max(axis=1)
    if len(month_index) >= 24:
        prev = pivot.iloc[:, -24:-12].sum(axis=1)
        recent = pivot.iloc[:, -12:].sum(axis=1)
        features["近12个月同比增长率"] = np.where(prev > 0, (recent - prev) / prev, np.nan)
    else:
        features["近12个月同比增长率"] = np.nan

    features = features.replace([np.inf, -np.inf], np.nan)
    # 缺少可计算增长率的市场用样本中位数填补；波动系数同理。
    for col in features.columns:
        med = features[col].median()
        features[col] = features[col].fillna(med if pd.notna(med) else 0)
    # 对金额类变量做 log1p，减轻头部市场的极端量级影响。
    model_features = features.copy()
    for col in ["累计出口额", "月均出口额", "最高月出口额"]:
        model_features[col] = np.log1p(model_features[col].clip(lower=0))
    scaler = StandardScaler()
    X = scaler.fit_transform(model_features)
    names = [idx[1] if isinstance(idx, tuple) else str(idx) for idx in features.index]
    return features, X, names


def render_tab_clustering(source_df: pd.DataFrame):
    st.subheader("出口目的地市场聚类与画像")
    st.caption("使用市场规模、增长、波动和出口活跃度构造市场特征，再以 K-means 识别相似市场群体。聚类是探索性分组，不代表因果或市场评级。")
    features, X, names = build_market_cluster_features(source_df)
    if features is None or len(features) < 3:
        st.warning("可用目的地少于3个，暂时无法进行有意义的 K-means 聚类。")
        return
    max_k = min(6, len(features) - 1)
    k = st.slider("聚类数量 K", min_value=2, max_value=max_k, value=min(3, max_k), key="cluster_k")
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels) if len(set(labels)) > 1 and len(features) > k else np.nan
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    result = features.copy()
    result["聚类类别"] = labels.astype(str)
    result["贸易伙伴名称"] = [idx[1] if isinstance(idx, tuple) else str(idx) for idx in result.index]
    result = result.reset_index(drop=True)
    result["PCA1"] = coords[:, 0]
    result["PCA2"] = coords[:, 1]
    c1, c2, c3 = st.columns(3)
    c1.metric("目的地数量", f"{len(result):,}")
    c2.metric("聚类数量", str(k))
    c3.metric("轮廓系数", f"{score:.3f}" if pd.notna(score) else "不可计算")
    fig = px.scatter(result, x="PCA1", y="PCA2", color="聚类类别",
                     hover_name="贸易伙伴名称", hover_data=["累计出口额", "近12个月同比增长率", "月度波动系数"],
                     title="目的地市场 PCA 二维投影")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"PCA前两个主成分解释方差占比：{pca.explained_variance_ratio_.sum():.1%}。二维图用于观察相对位置，不能完整代表高维差异。")
    summary = result.groupby("聚类类别").agg(
        市场数量=("贸易伙伴名称", "count"),
        平均累计出口额=("累计出口额", "mean"),
        平均月度波动系数=("月度波动系数", "mean"),
        平均出口活跃月份占比=("出口活跃月份占比", "mean"),
        平均近12个月同比增长率=("近12个月同比增长率", "mean"),
    ).reset_index()
    st.markdown("#### 各聚类群体的特征概况")
    st.dataframe(summary.round(4), use_container_width=True, hide_index=True)
    st.markdown("#### 市场成员")
    st.dataframe(result.sort_values(["聚类类别", "累计出口额"], ascending=[True, False]).round(4),
                 use_container_width=True, hide_index=True)
    st.download_button("下载市场聚类结果 CSV", result.to_csv(index=False).encode("utf-8-sig"),
                       "market_clusters.csv", "text/csv", key="download_clusters")


# =========================================================
# 新增：线性回归与随机森林月度预测对比
# =========================================================
def make_lag_features(series: pd.Series) -> pd.DataFrame:
    """构造严格基于历史值的滞后特征。"""
    s = series.astype(float).copy()
    frame = pd.DataFrame(index=s.index)
    for lag in [1, 2, 3, 6, 12]:
        frame[f"lag_{lag}"] = s.shift(lag)
    frame["rolling_mean_3"] = s.shift(1).rolling(3).mean()
    frame["rolling_mean_6"] = s.shift(1).rolling(6).mean()
    frame["month"] = frame.index.month
    frame["month_sin"] = np.sin(2 * np.pi * frame.index.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame.index.month / 12)
    frame["target"] = s
    return frame.dropna()


def _recursive_ml_predictions(model, history: pd.Series, horizon: int) -> np.ndarray:
    """仅使用预测起点之前的历史值，递归生成多步预测。"""
    hist = history.astype(float).copy()
    predictions = []
    for _ in range(horizon):
        next_month = hist.index[-1] + pd.offsets.MonthBegin(1)
        row = {}
        for lag in [1, 2, 3, 6, 12]:
            row[f"lag_{lag}"] = hist.iloc[-lag]
        row["rolling_mean_3"] = hist.iloc[-3:].mean()
        row["rolling_mean_6"] = hist.iloc[-6:].mean()
        row["month"] = next_month.month
        row["month_sin"] = np.sin(2 * np.pi * next_month.month / 12)
        row["month_cos"] = np.cos(2 * np.pi * next_month.month / 12)
        pred = max(0.0, float(model.predict(pd.DataFrame([row]))[0]))
        predictions.append(pred)
        hist.loc[next_month] = pred
    return np.asarray(predictions, dtype=float)


def evaluate_ml_forecasts(monthly_series: pd.Series, horizon: int = 6):
    """末12个月留出回测；机器学习模型采用固定预测起点的递归多步预测。"""
    if len(monthly_series) < 36:
        return None, "建议至少提供36个月连续月度数据。"
    train_series, test_series = monthly_series.iloc[:-12], monthly_series.iloc[-12:]
    train_frame = make_lag_features(train_series)
    if len(train_frame) < 24:
        return None, "可用于监督学习的训练样本不足。"
    models = {
        "线性回归": LinearRegression(),
        "随机森林": RandomForestRegressor(n_estimators=300, max_depth=6,
                                          min_samples_leaf=2, random_state=42, n_jobs=-1),
    }
    metrics, test_predictions = [], {}
    for name, model in models.items():
        model.fit(train_frame.drop(columns="target"), train_frame["target"])
        pred = _recursive_ml_predictions(model, train_series, len(test_series))
        actual = test_series.to_numpy(dtype=float)
        metrics.append({
            "模型": name,
            "MAE（元）": mean_absolute_error(actual, pred),
            "RMSE（元）": mean_squared_error(actual, pred) ** 0.5,
            "WAPE（%）": (np.abs(actual - pred).sum() / max(np.abs(actual).sum(), 1e-9)) * 100,
        })
        test_predictions[name] = pred

    # 季节性朴素基准：预测测试期每个月时，使用其前12个月的实际观测。
    naive_pred = np.asarray([monthly_series.get(d - pd.DateOffset(months=12), np.nan)
                             for d in test_series.index], dtype=float)
    if not np.isnan(naive_pred).any():
        actual = test_series.to_numpy(dtype=float)
        metrics.append({
            "模型": "季节性朴素基准",
            "MAE（元）": mean_absolute_error(actual, naive_pred),
            "RMSE（元）": mean_squared_error(actual, naive_pred) ** 0.5,
            "WAPE（%）": (np.abs(actual - naive_pred).sum() / max(np.abs(actual).sum(), 1e-9)) * 100,
        })
        test_predictions["季节性朴素基准"] = naive_pred

    # 用完整历史训练机器学习模型，分别生成未来预测序列。
    full_frame = make_lag_features(monthly_series)
    future_by_model = {}
    for name, model in models.items():
        model.fit(full_frame.drop(columns="target"), full_frame["target"])
        future_by_model[name] = _recursive_ml_predictions(model, monthly_series, horizon)
    best_ml = min([m for m in metrics if m["模型"] in models], key=lambda x: x["RMSE（元）"])["模型"]
    future_index = pd.date_range(monthly_series.index[-1] + pd.offsets.MonthBegin(1),
                                 periods=horizon, freq="MS")
    return {
        "metrics": pd.DataFrame(metrics),
        "test": pd.DataFrame({"月份": test_series.index, "实际值": test_series.values, **test_predictions}),
        "future_by_model": {name: pd.DataFrame({"月份": future_index, "预测出口额": values})
                            for name, values in future_by_model.items()},
        "best_ml_model": best_ml,
    }, None


def render_tab_ml_forecast(source_df: pd.DataFrame):
    st.subheader("机器学习预测模型比较")
    st.caption("采用滞后出口额、滚动均值和月份季节特征预测月度出口额；以最后12个月作为测试集。模型仅作方法比较，不能据此保证未来表现。")
    options = ["全部市场"] + sorted(source_df["贸易伙伴名称"].dropna().unique().tolist())
    selected = st.selectbox("预测对象", options, key="ml_forecast_market")
    subset = source_df if selected == "全部市场" else source_df[source_df["贸易伙伴名称"] == selected]
    monthly_s = subset.groupby("月份")["人民币"].sum().sort_index()
    monthly_s.index = pd.to_datetime(monthly_s.index).to_period("M").to_timestamp()
    monthly_s = monthly_s.groupby(level=0).sum()
    full, missing = ensure_full_months(monthly_s)
    if len(missing):
        st.warning(f"发现 {len(missing)} 个未出现月份。为避免把数据缺失误判为零出口，当前不进行机器学习预测。")
        st.write(missing.strftime("%Y-%m").tolist())
        return
    horizon = st.slider("未来预测月数", 1, 12, 6, key="ml_forecast_horizon")
    result, error = evaluate_ml_forecasts(full, horizon)
    if error:
        st.warning(error)
        return
    st.markdown(f"机器学习模型中，回测 RMSE 较低的是：**{result['best_ml_model']}**。")
    st.dataframe(result["metrics"].round(3), use_container_width=True, hide_index=True)
    test_long = result["test"].melt(id_vars="月份", var_name="序列", value_name="出口额")
    fig = px.line(test_long, x="月份", y="出口额", color="序列", markers=True, title="末12个月递归回测结果")
    st.plotly_chart(fig, use_container_width=True)
    future = result["future_by_model"][result["best_ml_model"]]
    st.caption("未来预测采用该机器学习模型；模型比较仅限本次数据和测试区间。")
    fig2 = px.line(future, x="月份", y="预测出口额", markers=True, title="未来出口额预测")
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(future.round(2), use_container_width=True, hide_index=True)
    st.download_button("下载机器学习预测结果 CSV", future.to_csv(index=False).encode("utf-8-sig"),
                       "ml_export_forecast.csv", "text/csv", key="download_ml_forecast")



def render_tab_unified_forecast(source_df: pd.DataFrame):
    """在同一预测起点和测试区间下比较四类模型，并展示全局最优模型预测。"""
    st.markdown("#### 预测对象与参数")
    options = ["全部市场"] + sorted(source_df["贸易伙伴名称"].dropna().unique().tolist())
    selected = st.selectbox("选择预测对象", options, key="unified_forecast_market")
    subset = source_df if selected == "全部市场" else source_df[source_df["贸易伙伴名称"] == selected]
    monthly_s = subset.groupby("月份")["人民币"].sum().sort_index()
    monthly_s.index = pd.to_datetime(monthly_s.index).to_period("M").to_timestamp()
    monthly_s = monthly_s.groupby(level=0).sum()
    full, missing = ensure_full_months(monthly_s)
    if len(missing):
        st.warning(f"发现 {len(missing)} 个未出现月份。为避免把数据缺失误判为零出口，当前不进行预测。")
        st.write(missing.strftime("%Y-%m").tolist())
        return
    if len(full) < 36:
        st.warning("目前有效月度数据不足36个月，建议补充历史数据后再进行模型比较。")
        return
    horizon = st.slider("未来预测月数", 1, 12, 6, key="unified_forecast_horizon")

    classic = fit_forecast(full, horizon)
    ml, ml_error = evaluate_ml_forecasts(full, horizon)
    if ml_error or classic is None or ml is None:
        st.warning(ml_error or "当前数据暂时无法完成模型比较。")
        return
    if "error" in classic:
        st.error(f"经典时间序列模型运行失败：{classic['error']}")
        return

    classic_metrics = classic["metrics_df"].rename(columns={"WAPE(%)": "WAPE（%）"})
    ml_metrics = ml["metrics"].copy()
    ml_metrics = ml_metrics[ml_metrics["模型"] != "季节性朴素基准"]  # 去除重复的基准行
    all_metrics = pd.concat([classic_metrics, ml_metrics], ignore_index=True)
    all_metrics = all_metrics.sort_values("RMSE（元）", ascending=True).reset_index(drop=True)
    best_model = str(all_metrics.iloc[0]["模型"])

    st.markdown("#### 四种模型的统一回测比较")
    st.caption("统一使用最后12个月作为测试集；经典模型按固定预测起点预测整个测试期，机器学习模型采用递归多步预测。测试期实际值不会作为后续预测特征。")
    st.dataframe(
        all_metrics.round(3), use_container_width=True, hide_index=True,
        column_config={
            "MAE（元）": st.column_config.NumberColumn(format="%,.2f"),
            "RMSE（元）": st.column_config.NumberColumn(format="%,.2f"),
            "WAPE（%）": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )
    st.success(f"在当前测试区间内，RMSE 最低的模型为：{best_model}。")

    test = pd.DataFrame({
        "月份": classic["test_index"],
        "实际值": classic["test_actual"],
        "季节性朴素模型": classic["test_naive"],
        "Holt-Winters指数平滑": classic["test_ets"],
    })
    for model_name in ["线性回归", "随机森林"]:
        test[model_name] = ml["test"][model_name].to_numpy()
    test_long = test.melt(id_vars="月份", var_name="序列", value_name="出口额")
    fig = px.line(test_long, x="月份", y="出口额", color="序列", markers=True, title="四种模型：末12个月回测预测与实际值")
    fig.update_layout(hovermode="x unified", xaxis_title="月份", yaxis_title="出口额（人民币）")
    st.plotly_chart(fig, use_container_width=True)

    future_by_model = dict(classic["future_by_model"])
    future_by_model.update(ml["future_by_model"])
    future = future_by_model[best_model].copy()
    st.markdown("#### 未来出口额预测")
    st.caption(f"根据当前测试区间 RMSE，暂以 {best_model} 生成未来预测。该选择仅依据当前历史回测，不代表未来必然最优。")
    hist = pd.DataFrame({"月份": full.index, "出口额": full.values, "类型": "历史实际值"})
    fut = future.rename(columns={"预测出口额": "出口额"}).assign(类型="未来预测值")
    chart = pd.concat([hist, fut], ignore_index=True)
    fig_future = px.line(chart, x="月份", y="出口额", color="类型", markers=True, title=f"未来{horizon}个月出口额预测")
    fig_future.update_layout(hovermode="x unified", xaxis_title="月份", yaxis_title="出口额（人民币）")
    st.plotly_chart(fig_future, use_container_width=True)
    st.dataframe(future.round(2), use_container_width=True, hide_index=True)
    export = future.copy()
    export["预测模型"] = best_model
    st.download_button("下载统一模型预测结果 CSV", export.to_csv(index=False).encode("utf-8-sig"),
                       "unified_export_forecast.csv", "text/csv", key="download_unified_forecast")



# =========================================================
# Tab 6：AI 智能诊断
# =========================================================

AI_SYSTEM_PROMPT = """你是一名专业的国际贸易数据分析师。
请严格遵守以下规则：
1. 只能使用用户提供的数据，不得编造数字、国家排名或事实。
2. 不得把相关关系解释为因果关系。
3. 如果某项指标为null，必须说明该指标无法计算，不得自行补齐。
4. 必须明确分析的时间区间。
5. 区分数据事实、分析判断和建议。
6. 不得仅凭短期增长就断言市场具有长期潜力。
7. 不得将当前所选商品的整体数据解释为某个具体细分产品的数据。
8. 使用清晰、专业、自然的中文。
9. 报告分为：市场概况、增长表现、风险提示、市场建议四个部分。
10. 建议必须能追溯到提供的指标，不得提出缺乏数据基础的具体市场事实。
"""


def build_ai_payload(period_df: pd.DataFrame) -> dict | None:
    """准备传给大模型的数据。返回 dict 或 None（月份不完整）。"""
    data = period_df.copy()
    data["人民币"] = pd.to_numeric(data["人民币"], errors="coerce")
    data["月份"] = to_period_month(data["月份"])
    data = data.dropna(subset=["人民币", "月份", "贸易伙伴编码", "贸易伙伴名称"])
    if data.empty:
        return None

    monthly = data.groupby("月份")["人民币"].sum().sort_index()
    stats = last_12_vs_previous_12(monthly)
    if not stats["complete"]:
        return {"incomplete": True, "recent_months": stats["recent_months"],
                "previous_months": stats["previous_months"]}

    recent, prev = stats["recent_months"], stats["previous_months"]
    market_monthly = data.groupby(["贸易伙伴编码", "贸易伙伴名称", "月份"])["人民币"].sum().reset_index()

    rows = []
    for (code, name), g in market_monthly.groupby(["贸易伙伴编码", "贸易伙伴名称"]):
        s = g.set_index("月份")["人民币"].reindex(list(prev) + list(recent), fill_value=0)
        pv, rv = s.iloc[:12].sum(), s.iloc[12:]
        growth = (rv.sum() - pv) / pv * 100 if pv > 0 else None
        share = rv.sum() / stats["recent_total"] * 100 if stats["recent_total"] > 0 else None
        rows.append({
            "贸易伙伴编码": str(code), "贸易伙伴名称": str(name),
            "最近12个月出口额": float(rv.sum()), "此前12个月出口额": float(pv),
            "同比增长率(%)": round(float(growth), 2) if growth is not None else None,
            "市场份额(%)": round(float(share), 2) if share is not None else None,
            "月度波动系数": round(calc_cv(rv), 3) if calc_cv(rv) == calc_cv(rv) else None,
        })
    mdf = pd.DataFrame(rows)
    mdf = mdf[mdf["最近12个月出口额"] > 0].copy()
    hhi_val = float((mdf["市场份额(%)"].dropna() ** 2).sum())
    top_markets = mdf.sort_values("最近12个月出口额", ascending=False).head(10).to_dict(orient="records")
    monthly_cv = calc_cv(monthly.reindex(recent))

    payload = {
        "商品类别": f"{chosen_code} — {chosen_name}",
        "数据范围": {
            "最近12个月": f"{recent[0]:%Y-%m} 至 {recent[-1]:%Y-%m}",
            "同比基准期": f"{prev[0]:%Y-%m} 至 {prev[-1]:%Y-%m}",
        },
        "整体指标": {
            "最近12个月出口额_人民币": round(stats["recent_total"], 2),
            "此前12个月出口额_人民币": round(stats["previous_total"], 2),
            "同比增长率_pct": round(stats["growth"], 2) if stats["growth"] is not None else None,
            "月度出口额波动系数": round(monthly_cv, 3) if monthly_cv == monthly_cv else None,
            "HHI市场集中度": round(hhi_val, 2),
            "前五大市场份额_pct": round(float(mdf.nlargest(5, "最近12个月出口额")["市场份额(%)"].sum()), 2),
        },
        "主要出口市场_按最近12个月出口额排序": top_markets,
    }
    return {"payload": payload, "market_df": mdf, "recent_months": recent,
            "previous_months": prev, "recent_total": stats["recent_total"],
            "growth": stats["growth"], "hhi": hhi_val}


def call_deepseek(task_instruction: str, payload: dict) -> str:
    client = OpenAI(api_key=st.secrets["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    user_prompt = (
        task_instruction
        + "\n\n以下是由 Python 计算得到的数据：\n"
        + json.dumps(payload, ensure_ascii=False, allow_nan=False)
    )
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "system", "content": AI_SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
        max_tokens=1800, temperature=0.3,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return response.choices[0].message.content


def render_tab_ai(period_df: pd.DataFrame):
    st.subheader("AI 智能市场诊断")
    st.markdown("基于海关出口数据及平台计算指标，利用 DeepSeek 生成市场分析与风险提示。")

    info = build_ai_payload(period_df)
    if info is None:
        st.warning("当前没有可用于 AI 分析的数据。")
        return
    if info.get("incomplete"):
        st.warning("最近24个月的数据月份不完整。为避免同比结果失真，请先检查上传的数据文件。")
        return

    payload = info["payload"]
    market_df = info["market_df"]
    recent, prev = info["recent_months"], info["previous_months"]

    analysis_type = st.radio("选择分析范围", ["整体市场分析", "重点市场分析"],
                             horizontal=True, key="ai_analysis_type")
    selected_market = None
    if analysis_type == "重点市场分析":
        selected_market = st.selectbox("选择贸易伙伴",
                                       sorted(market_df["贸易伙伴名称"].unique().tolist()),
                                       key="ai_selected_market")

    st.markdown("### 本次分析的数据范围")
    c1, c2, c3 = st.columns(3)
    c1.metric("最近12个月出口额", format_export_amount(info["recent_total"]),
              help=f"完整数值：{info['recent_total']:,.2f} 元")
    c2.metric("最近12个月同比增长",
              f"{info['growth']:.2f}%" if info["growth"] is not None else "无法计算")
    c3.metric("市场集中度 HHI", f"{info['hhi']:.1f}")
    st.caption(f"最近12个月：{recent[0]:%Y-%m} 至 {recent[-1]:%Y-%m}；"
               f"同比基准：{prev[0]:%Y-%m} 至 {prev[-1]:%Y-%m}")

    if selected_market is not None:
        row = market_df[market_df["贸易伙伴名称"] == selected_market].iloc[0]
        payload["重点市场"] = row.to_dict()

    st.markdown("### 生成 AI 分析报告")
    st.caption("模型将根据上述计算结果生成分析，不会重新计算或修改原始指标。")

    if st.button("生成 AI 市场诊断报告", type="primary", key="generate_ai_report"):
        try:
            if analysis_type == "整体市场分析":
                task = ("请对当前所选商品的整体出口市场进行分析。重点分析整体出口规模、同比变化、"
                        "市场集中度、主要目的地市场，以及增长机会和风险。")
            else:
                task = (f"请重点分析贸易伙伴“{selected_market}”。结合其出口规模、同比增长率、"
                        "市场份额和波动系数，判断其近期表现，并提出审慎的市场观察建议。")
            report = call_deepseek(task, payload)
            st.session_state["ai_market_report"] = report
            st.session_state["ai_market_report_market"] = selected_market or "整体市场"
        except Exception as e:
            st.error(f"AI 分析生成失败：{e}")

    if st.session_state.get("ai_market_report"):
        st.divider()
        st.markdown("### AI 市场诊断报告")
        st.caption("分析范围：" + st.session_state.get("ai_market_report_market", "整体市场"))
        report = st.session_state["ai_market_report"]
        st.markdown(report)
        st.download_button("下载 AI 分析报告", data=report,
                           file_name="AI市场诊断报告.md", mime="text/markdown",
                           key="download_ai_report")

    with st.expander("API 连接测试"):
        st.caption("仅在需要排查 AI 服务配置时使用。")
        if st.button("测试 DeepSeek API 连接", key="test_deepseek_api"):
            try:
                reply = call_deepseek("请用一句话介绍出口数据分析的价值。", {})
                st.success("DeepSeek API 连接成功！")
                st.write(reply)
            except Exception as e:
                st.error(f"API 调用失败：{e}")


# =========================================================
# Tab 7：数据质量
# =========================================================

def render_tab_qa(raw_df, df, period_df, qa, aggregate_mask,
                  duplicate_rows, months_count, partners_count):
    st.markdown("#### 数据质量检查")
    rows = [
        ("原始记录数", len(raw_df)),
        ("完全重复记录数（未自动删除）", int(raw_df.duplicated().sum())),
        ("商品类别数量（全部上传文件）", int(raw_df["商品编码"].nunique()) if "商品编码" in raw_df else 0),
        ("清洗后有效记录数", len(df)),
        ("所选月份范围记录数", len(period_df)),
        ("无法识别的月份", qa["invalid_month"]),
        ("无法转换为数值的出口额", qa["invalid_amount"]),
        ("贸易伙伴名为空的记录（原始数据）", qa["blank_partner"]),
        ("疑似汇总行", qa["aggregate_rows"]),
        ("重复业务键涉及的记录数（当前范围）", duplicate_rows),
        ("月份数量（当前范围）", months_count),
        ("目的地数量（当前范围）", partners_count),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["检查项", "结果"]),
                 use_container_width=True, hide_index=True)
    if duplicate_rows:
        st.warning("发现重复的“月份 + 商品编码 + 贸易伙伴编码 + 贸易伙伴名”记录。"
                   "请确认它们是可加总的拆分项，还是重复导出导致的重复记录。")
    else:
        st.success("当前筛选范围内未发现重复业务键。")
    if aggregate_mask.any():
        st.caption("系统按贸易伙伴名中的“合计、总计、全部、全球、世界”等关键词识别疑似汇总行。"
                   "请以原始数据字典和网站统计口径为准，不要盲目排除或保留。")

    st.markdown("---")
    st.caption("口径说明：当前总出口额为所选范围内各贸易伙伴记录的加总。"
               "若源文件含有汇总行、特殊贸易伙伴或统计口径差异，需先核验后再解释。"
               "HHI 为描述性市场集中度指标，不直接等同于市场风险。")

# =========================================================
# Tab 8：报告生成
# =========================================================

def build_report_context(period_df: pd.DataFrame, horizon: int) -> dict | None:
    """汇总生成 HTML 报告所需的全部数据。"""
    data = period_df.copy()
    data["人民币"] = pd.to_numeric(data["人民币"], errors="coerce")
    data["月份"] = to_period_month(data["月份"])
    data = data.dropna(subset=["人民币", "月份", "贸易伙伴编码", "贸易伙伴名称"])
    if data.empty:
        return None

    monthly = data.groupby("月份")["人民币"].sum().sort_index()
    monthly_full, missing = ensure_full_months(monthly)

    total_export = float(monthly_full.sum())
    monthly_avg = float(monthly_full.mean())
    latest, first = monthly_full.index.max(), monthly_full.index.min()

    stats = last_12_vs_previous_12(monthly_full)
    has_24m = stats["complete"] and len(missing) == 0

    market_monthly = data.groupby(["贸易伙伴编码", "贸易伙伴名称", "月份"])["人民币"].sum().reset_index()
    market_total = market_monthly.groupby(["贸易伙伴编码", "贸易伙伴名称"])["人民币"].sum().reset_index(name="累计出口额")
    market_total = market_total.sort_values("累计出口额", ascending=False)
    total_share_base = market_total["累计出口额"].sum()
    market_total["累计市场份额(%)"] = (
        market_total["累计出口额"] / total_share_base * 100 if total_share_base > 0 else 0
    )
    top5_share = float(market_total.head(5)["累计市场份额(%)"].sum())
    hhi_total = float((market_total["累计市场份额(%)"] ** 2).sum())

    opp = pd.DataFrame()
    if has_24m:
        recent, prev = stats["recent_months"], stats["previous_months"]
        recent_m = market_monthly[market_monthly["月份"].isin(recent)]
        prev_m = market_monthly[market_monthly["月份"].isin(prev)]
        r_by = recent_m.groupby(["贸易伙伴编码", "贸易伙伴名称"])["人民币"].sum()
        p_by = prev_m.groupby(["贸易伙伴编码", "贸易伙伴名称"])["人民币"].sum()

        rows = []
        for _, r in market_total.iterrows():
            key = (r["贸易伙伴编码"], r["贸易伙伴名称"])
            rv, pv = float(r_by.get(key, 0)), float(p_by.get(key, 0))
            growth = (rv - pv) / pv * 100 if pv > 0 else np.nan
            series = (recent_m[(recent_m["贸易伙伴编码"] == key[0])
                               & (recent_m["贸易伙伴名称"] == key[1])]
                      .set_index("月份")["人民币"].reindex(recent, fill_value=0))
            share = rv / stats["recent_total"] * 100 if stats["recent_total"] > 0 else np.nan
            rows.append({
                "贸易伙伴编码": key[0], "贸易伙伴名称": key[1],
                "最近12个月出口额": rv, "同比增长率(%)": growth,
                "市场份额(%)": share, "波动系数": calc_cv(series),
            })
        opp = pd.DataFrame(rows)
        opp = opp[opp["最近12个月出口额"] > 0].copy()
        if not opp.empty:
            opp["增长得分"] = opp["同比增长率(%)"].rank(pct=True).fillna(0.5) * 100
            opp["规模得分"] = opp["市场份额(%)"].rank(pct=True).fillna(0.5) * 100
            opp["稳定性得分"] = opp["波动系数"].rank(ascending=False, pct=True).fillna(0.5) * 100
            opp["综合得分"] = (opp["增长得分"] * 0.40 + opp["规模得分"] * 0.35
                              + opp["稳定性得分"] * 0.25)
            opp = opp.sort_values("综合得分", ascending=False)
            opp.insert(0, "排名", range(1, len(opp) + 1))

    forecast = fit_forecast(monthly_full, horizon) if (len(monthly_full) >= 36 and len(missing) == 0) else None
    if forecast and "error" in forecast:
        forecast = None

    return {
        "monthly": monthly_full, "missing": missing,
        "total_export": total_export, "monthly_avg": monthly_avg,
        "first": first, "latest": latest,
        "stats": stats, "has_24m": has_24m,
        "market_total": market_total, "top5_share": top5_share,
        "hhi_total": hhi_total, "opp": opp, "forecast": forecast,
    }


def build_report_html(ctx: dict, ai_report: str) -> str:
    monthly = ctx["monthly"]
    first, latest = ctx["first"], ctx["latest"]
    stats = ctx["stats"]
    has_24m = ctx["has_24m"]
    market_total = ctx["market_total"]
    opp = ctx["opp"]
    forecast = ctx["forecast"]

    growth_text = f"{stats['growth']:.2f}%" if has_24m and stats["growth"] is not None else "无法计算"
    if has_24m and stats["growth"] is not None:
        growth_sentence = (f"最近12个月出口额为 {stats['recent_total']:,.2f} 元，"
                           f"相较此前12个月同比变化 {growth_text}。")
        trend_judgement = ("最近12个月出口额同比增长。" if stats["growth"] > 0
                           else "最近12个月出口额同比下降。" if stats["growth"] < 0
                           else "最近12个月出口额同比基本持平。")
    else:
        growth_sentence = "由于最近24个月数据不完整，本报告不提供整体出口额同比增长判断。"
        trend_judgement = "当前无法判断最近12个月的同比趋势。"

    top_names = "、".join(market_total.head(5)["贸易伙伴名称"].astype(str).tolist())
    report_summary = (
        f"本报告分析当前所选商品的出口市场表现。"
        f"当前数据覆盖 {first:%Y年%m月} 至 {latest:%Y年%m月}，共包含 {len(monthly)} 个月度记录。\n\n"
        f"数据期间累计出口额为 {ctx['total_export']:,.2f} 元，月均出口额为 {ctx['monthly_avg']:,.2f} 元。"
        f"{growth_sentence}\n\n{trend_judgement}\n\n"
        f"按当前数据期间累计出口额计算，主要出口市场包括：{top_names}。"
        f"前五大市场累计份额为 {ctx['top5_share']:.2f}%；市场集中度 HHI 为 {ctx['hhi_total']:.2f}。"
    )

    # 图表
    if forecast:
        trend_df = pd.concat([
            pd.DataFrame({"月份": monthly.index, "出口额": monthly.values, "类型": "历史实际值"}),
            pd.DataFrame({"月份": forecast["future_df"]["月份"],
                          "出口额": forecast["future_df"]["预测出口额"], "类型": "未来预测值"}),
        ], ignore_index=True)
    else:
        trend_df = pd.DataFrame({"月份": monthly.index, "出口额": monthly.values, "类型": "历史实际值"})
    trend_fig = px.line(trend_df, x="月份", y="出口额", color="类型", markers=True,
                        title="月度出口趋势及未来预测")
    trend_fig.update_layout(xaxis_title="月份", yaxis_title="出口额（人民币）", hovermode="x unified")
    trend_html = pio.to_html(trend_fig, full_html=False, include_plotlyjs=True)

    top10 = market_total.head(10).copy()
    market_fig = px.bar(top10.sort_values("累计出口额"), x="累计出口额", y="贸易伙伴名称",
                        orientation="h", title="累计出口额前十位市场")
    market_fig.update_layout(xaxis_title="累计出口额（人民币）", yaxis_title="贸易伙伴")
    market_html = pio.to_html(market_fig, full_html=False, include_plotlyjs=False)

    market_table_html = top10.to_html(index=False, border=0, classes="report-table",
                                      float_format=lambda x: f"{x:,.2f}")

    if not opp.empty:
        opp_html = opp[["排名", "贸易伙伴名称", "最近12个月出口额", "同比增长率(%)",
                        "市场份额(%)", "波动系数", "综合得分"]].head(10).to_html(
            index=False, border=0, classes="report-table", float_format=lambda x: f"{x:,.2f}")
    else:
        opp_html = "<p>当前数据不足以生成市场机会评价。</p>"

    if forecast:
        forecast_html = forecast["future_df"].to_html(
            index=False, border=0, classes="report-table", float_format=lambda x: f"{x:,.2f}")
        forecast_text = (f"本次采用模型：{forecast['model_name']}。"
                         "模型根据最近12个月历史回测的RMSE进行选择。")
        backtest_text = (f"历史回测RMSE：季节性朴素模型 {forecast['naive_rmse']:,.2f} 元；"
                         f"Holt-Winters模型 {forecast['ets_rmse']:,.2f} 元。")
    else:
        forecast_html = "<p>当前没有可用的预测结果。</p>"
        forecast_text = "当前没有可用的预测结果。"
        backtest_text = ""

    ai_html = ("<pre class='ai-report'>" + html.escape(ai_report) + "</pre>"
               if ai_report else "<p>尚未生成AI诊断报告。</p>")

    conclusion = (
        f"本次分析覆盖当前所选商品，数据期间为 {first:%Y年%m月} 至 {latest:%Y年%m月}。"
        f"累计出口额为 {ctx['total_export']:,.2f} 元，前五大市场份额为 {ctx['top5_share']:.2f}%，"
        f"HHI为 {ctx['hhi_total']:.2f}。{trend_judgement}"
        "市场机会综合得分是依据本平台设定的相对评分规则计算，仅用于当前样本内的市场比较，"
        "不代表市场成功概率。预测结果基于历史月度数据和回测表现，不构成对未来出口额的保证。"
    )

    summary_html = report_summary.replace("\n\n", "</p><p>")

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<title>{PRODUCT_LABEL}出口市场分析报告</title>
<style>
body {{ font-family: "Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;
        max-width:1100px; margin:40px auto; padding:0 28px; color:#253044;
        line-height:1.8; background:#fff; }}
h1 {{ text-align:center; margin-top:50px; margin-bottom:10px; color:#17365D; }}
.subtitle {{ text-align:center; color:#68778C; margin-bottom:45px; }}
h2 {{ color:#17365D; border-bottom:2px solid #DCE5EF; padding-bottom:8px; margin-top:42px; }}
h3 {{ color:#31577D; margin-top:28px; }}
.summary {{ background:#F3F6FA; padding:20px; border-radius:8px; }}
.report-table {{ width:100%; border-collapse:collapse; margin:18px 0; font-size:13px; }}
.report-table th,.report-table td {{ border:1px solid #DCE3EA; padding:9px; text-align:center; }}
.report-table th {{ background:#EAF0F6; }}
.ai-report {{ white-space:pre-wrap; overflow-wrap:break-word; font-family:inherit;
              line-height:1.8; background:#F7F8FA; padding:20px; border-radius:8px; }}
.chart {{ margin:25px 0; }}
.note {{ color:#667085; font-size:12px; }}
@media print {{ body {{ max-width:none; margin:15mm; padding:0; }}
              h2,h3 {{ break-after:avoid; }} .chart {{ break-inside:avoid; }} }}
</style></head><body>

<h1>{PRODUCT_LABEL}出口市场分析报告</h1>
<p class="subtitle">数据期间：{first:%Y年%m月}—{latest:%Y年%m月}</p>

<h2>一、数据概况</h2>
<div class="summary">
<p>累计出口额：{ctx['total_export']:,.2f} 元</p>
<p>月均出口额：{ctx['monthly_avg']:,.2f} 元</p>
<p>数据覆盖：{len(monthly)} 个月</p>
<p>最新数据月份：{latest:%Y年%m月}</p>
<p>最近12个月同比增长：{growth_text}</p>
<p>前五大市场份额：{ctx['top5_share']:.2f}%</p>
<p>HHI市场集中度：{ctx['hhi_total']:.2f}</p>
</div>

<h2>二、出口趋势分析</h2>
<p>{summary_html}</p>
<div class="chart">{trend_html}</div>

<h2>三、主要出口市场</h2>
<div class="chart">{market_html}</div>
{market_table_html}

<h2>四、市场机会与风险评价</h2>
{opp_html}

<h2>五、出口趋势预测</h2>
<p>{forecast_text}</p>
{forecast_html}
<p class="note">{backtest_text}</p>

<h2>六、AI智能市场诊断</h2>
{ai_html}

<h2>七、结论与说明</h2>
<p>{conclusion}</p>

<p class="note">说明：本报告依据用户上传的海关统计数据生成。市场机会综合得分为平台自定义相对评价指标；
趋势预测仅依据历史数据和模型回测结果，不构成对未来市场表现的保证。</p>

</body></html>"""


def render_tab_report(period_df: pd.DataFrame):
    st.subheader("综合出口市场分析报告")
    st.markdown("整合出口趋势、市场结构、机会诊断、预测结果和AI分析，自动生成可下载的综合报告。")

    horizon = st.slider("报告中的未来预测月份数", 1, 6, 3, key="report_forecast_horizon")
    ctx = build_report_context(period_df, horizon)
    if ctx is None:
        st.warning("当前没有可用于生成报告的数据。")
        return

    st.markdown("### 报告数据概况")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("数据覆盖月份", f"{len(ctx['monthly'])}个月")
    c2.metric("累计出口额", format_export_amount(ctx["total_export"]),
              help=f"完整数值：{ctx['total_export']:,.2f} 元")
    c3.metric("月均出口额", format_export_amount(ctx["monthly_avg"]),
              help=f"完整数值：{ctx['monthly_avg']:,.2f} 元")
    c4.metric("最新数据月份", ctx["latest"].strftime("%Y-%m"))
    if len(ctx["missing"]) > 0:
        st.warning("检测到缺失月份，报告会标明数据不完整；涉及连续月份的同比和预测分析将谨慎处理。")

    # 报告预览
    st.markdown("### 报告预览")
    monthly = ctx["monthly"]
    forecast = ctx["forecast"]
    if forecast:
        trend_df = pd.concat([
            pd.DataFrame({"月份": monthly.index, "出口额": monthly.values, "类型": "历史实际值"}),
            pd.DataFrame({"月份": forecast["future_df"]["月份"],
                          "出口额": forecast["future_df"]["预测出口额"], "类型": "未来预测值"}),
        ], ignore_index=True)
    else:
        trend_df = pd.DataFrame({"月份": monthly.index, "出口额": monthly.values, "类型": "历史实际值"})
    fig_trend = px.line(trend_df, x="月份", y="出口额", color="类型", markers=True,
                        title="月度出口趋势及未来预测")
    fig_trend.update_layout(xaxis_title="月份", yaxis_title="出口额（人民币）", hovermode="x unified")
    st.plotly_chart(fig_trend, use_container_width=True)

    top10 = ctx["market_total"].head(10)
    fig_market = px.bar(top10.sort_values("累计出口额"), x="累计出口额", y="贸易伙伴名称",
                        orientation="h", title="累计出口额前十位市场")
    fig_market.update_layout(xaxis_title="累计出口额（人民币）", yaxis_title="贸易伙伴")
    st.plotly_chart(fig_market, use_container_width=True)

    # 报告正文（与 HTML 一致）
    st.markdown("### 报告内容")
    stats = ctx["stats"]
    if ctx["has_24m"] and stats["growth"] is not None:
        growth_text = f"{stats['growth']:.2f}%"
        growth_sentence = (f"最近12个月出口额为 {stats['recent_total']:,.2f} 元，"
                           f"相较此前12个月同比变化 {growth_text}。")
        trend_judgement = ("最近12个月出口额同比增长。" if stats["growth"] > 0
                           else "最近12个月出口额同比下降。" if stats["growth"] < 0
                           else "最近12个月出口额同比基本持平。")
    else:
        growth_text = "无法计算"
        growth_sentence = "由于最近24个月数据不完整，本报告不提供整体出口额同比增长判断。"
        trend_judgement = "当前无法判断最近12个月的同比趋势。"

    top_names = "、".join(ctx["market_total"].head(5)["贸易伙伴名称"].astype(str).tolist())
    st.markdown("#### 一、数据概况与整体趋势")
    st.write(f"本报告分析当前所选商品的出口市场表现。"
             f"当前数据覆盖 {ctx['first']:%Y年%m月} 至 {ctx['latest']:%Y年%m月}，"
             f"共包含 {len(monthly)} 个月度记录。")
    st.write(f"数据期间累计出口额为 {ctx['total_export']:,.2f} 元，"
             f"月均出口额为 {ctx['monthly_avg']:,.2f} 元。{growth_sentence}")
    st.write(trend_judgement)
    st.write(f"按当前数据期间累计出口额计算，主要出口市场包括：{top_names}。"
             f"前五大市场累计份额为 {ctx['top5_share']:.2f}%；"
             f"市场集中度 HHI 为 {ctx['hhi_total']:.2f}。")

    st.markdown("#### 二、主要出口市场")
    show_market = ctx["market_total"].head(10).copy()
    show_market["累计出口额"] = show_market["累计出口额"].map(lambda x: f"{x:,.2f}")
    show_market["累计市场份额(%)"] = show_market["累计市场份额(%)"].map(lambda x: f"{x:.2f}%")
    st.dataframe(show_market, use_container_width=True, hide_index=True)

    st.markdown("#### 三、市场机会评价")
    if not ctx["opp"].empty:
        show_opp = ctx["opp"][["排名", "贸易伙伴名称", "最近12个月出口额",
                               "同比增长率(%)", "市场份额(%)", "波动系数", "综合得分"]].head(10).copy()
        for col, fmt in [("最近12个月出口额", "{:,.2f}"), ("同比增长率(%)", "{:.2f}%"),
                         ("市场份额(%)", "{:.2f}%"), ("波动系数", "{:.3f}"),
                         ("综合得分", "{:.2f}")]:
            show_opp[col] = show_opp[col].map(lambda x, f=fmt: f.format(x) if pd.notna(x) else "—")
        st.dataframe(show_opp, use_container_width=True, hide_index=True)
    else:
        st.info("当前数据不足以生成最近12个月市场机会评价。")

    st.markdown("#### 四、出口趋势预测")
    if forecast:
        st.write(f"本次采用模型：{forecast['model_name']}。模型根据最近12个月历史回测的RMSE进行选择。")
        show_fc = forecast["future_df"].copy()
        show_fc["预测出口额"] = show_fc["预测出口额"].map(lambda x: f"{x:,.2f}")
        st.dataframe(show_fc, use_container_width=True, hide_index=True)
        st.write(f"历史回测RMSE：季节性朴素模型 {forecast['naive_rmse']:,.2f} 元；"
                 f"Holt-Winters模型 {forecast['ets_rmse']:,.2f} 元。")
    else:
        st.info("当前没有可用的预测结果。")

    st.markdown("#### 五、AI智能市场诊断")
    ai_report = st.session_state.get("ai_market_report", "")
    if ai_report:
        st.markdown(ai_report)
    else:
        st.info("尚未生成 AI 市场诊断报告。请先进入“AI智能诊断”页面生成报告，再返回本页面生成综合报告。")

    st.markdown("#### 六、结论与使用说明")
    st.write(f"本次分析覆盖当前所选商品，数据期间为 {ctx['first']:%Y年%m月} 至 {ctx['latest']:%Y年%m月}。"
             f"累计出口额为 {ctx['total_export']:,.2f} 元，前五大市场份额为 {ctx['top5_share']:.2f}%，"
             f"HHI为 {ctx['hhi_total']:.2f}。{trend_judgement}"
             "市场机会综合得分是依据本平台设定的相对评分规则计算，仅用于当前样本内的市场比较，"
             "不代表市场成功概率。预测结果基于历史月度数据和回测表现，不构成对未来出口额的保证。")

    st.divider()
    st.download_button(
        "下载完整市场分析报告（HTML）",
        data=build_report_html(ctx, ai_report).encode("utf-8"),
        file_name=f"{chosen_code}_出口市场分析报告.html",
        mime="text/html", type="primary", key="download_full_report",
    )
    st.caption("下载后使用浏览器打开报告。如需PDF，可在浏览器中选择“打印”→“另存为PDF”。")




# =========================================================
# 统一页面渲染：7个顶层模块
# =========================================================

with tab0:
    st.markdown("### 出口市场总体表现")
    st.caption("以当前所选商品及月份范围为分析对象。所有指标均由已上传的海关月度数据计算。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("累计出口额", format_export_amount(total_value))
    c2.metric("目的地市场数", f"{partners_count:,}")
    c3.metric("覆盖月份", f"{months_count} / {len(pd.date_range(start_month, end_month, freq='MS'))}")
    c4.metric("HHI（0–10,000）", f"{hhi:,.0f}")
    left, right = st.columns([1.5, 1])
    with left:
        fig = px.area(monthly, x="月份", y="人民币", title="月度出口额变化",
                      labels={"月份": "月份", "人民币": "出口额（人民币）"})
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top = market.head(8).sort_values("人民币")
        fig = px.bar(top, x="人民币", y="贸易伙伴名称", orientation="h",
                     title="主要出口目的地", labels={"人民币": "出口额", "贸易伙伴名称": "目的地"})
        st.plotly_chart(fig, use_container_width=True)
    top5_share = float(market.head(5)["市场份额(%)"].sum()) if not market.empty else np.nan
    st.info(f"当前前五大目的地市场份额为 {top5_share:.2f}%；集中度 HHI 为 {hhi:,.0f}。该指标反映市场结构，不应单独等同于风险结论。")
    st.markdown("#### 数据范围与分析对象")
    st.write(f"商品：{chosen_code} — {chosen_name}")
    st.write(f"月份：{start_month:%Y-%m} 至 {end_month:%Y-%m}")
    st.write(f"有效记录：{records_count:,} 条；数据文件：{len(uploaded_files)} 个。")
    if months_count < 24:
        st.warning("当前月份范围不足24个月，最近12个月同比及长期季节性分析可能无法开展。")

with tab1:
    render_tab_qa(raw_df, df, period_df, qa, aggregate_mask,
                  duplicate_rows, months_count, partners_count)

with tab2:
    st.markdown("### 出口市场表现")
    st.caption("从时间变化、目的地分布和不同市场对比三个角度描述出口表现。")
    section_a, section_b, section_c = st.tabs(["出口趋势", "目的地市场", "市场对比"])
    with section_a:
        render_tab_trend(monthly, months_count)
    with section_b:
        render_tab_market(market, top_n)
    with section_c:
        render_tab_compare(period_df, market)

with tab3:
    st.markdown("### 市场机会与细分")
    st.caption("先用统计指标识别市场增长与集中度特征，再通过无监督学习探索相似市场群体。")
    section_a, section_b = st.tabs(["市场机会诊断", "市场聚类画像（K-means）"])
    with section_a:
        render_tab_opportunity(period_df)
    with section_b:
        render_tab_clustering(period_df)

with tab4:
    st.markdown("### 出口趋势预测与模型比较")
    st.caption("整合经典时间序列与机器学习方法，在统一测试区间内比较四种模型，并使用回测表现较好的模型生成未来预测。")
    render_tab_unified_forecast(period_df)

with tab5:
    render_tab_ai(period_df)

with tab6:
    render_tab_report(period_df)
