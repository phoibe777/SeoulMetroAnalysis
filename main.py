from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 그래픽 화면이 없어도 PNG 파일을 저장할 수 있도록 설정
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "서울교통공사_역별 일별 시간대별 승하차인원_20251231.csv"
HOURS = [
    "06시이전", "06-07시간대", "07-08시간대", "08-09시간대", "09-10시간대",
    "10-11시간대", "11-12시간대", "12-13시간대", "13-14시간대",
    "14-15시간대", "15-16시간대", "16-17시간대", "17-18시간대",
    "18-19시간대", "19-20시간대", "20-21시간대", "21-22시간대",
    "22-23시간대", "23-24시간대", "24시이후",
]
KEYS = ["수송일자", "호선", "역번호"]
STATION_KEYS = ["호선", "역번호", "역명"]
COLORS = {"board": "#2171B5", "alight": "#E07B39", "weekday": "#2677B8", "weekend": "#D88236"}


def setup_korean_font():
    """운영체제마다 다른 한글 폰트 이름 중 설치된 것을 선택."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "NanumSquare", "NanumGothic", "Noto Sans CJK KR"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 170
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def load_data(path: Path):
    """CSV 읽기, 원본의 빈 행 제거, 필수 데이터 형식 검증."""
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")
    # 원본 CSV는 CP949로 저장되어 있음.
    raw = pd.read_csv(path, encoding="cp949", low_memory=False)
    input_rows = len(raw)
    raw = raw.dropna(how="all").copy()  # 원본 끝에 포함된 완전히 빈 행 제거
    required = ["연번", "수송일자", "호선", "역번호", "역명", "승하차구분"] + HOURS
    missing_cols = sorted(set(required) - set(raw.columns))
    if missing_cols:
        raise ValueError(f"CSV 필수 컬럼 누락: {missing_cols}")
    if raw[required].isna().any().any():
        raise ValueError("필수 컬럼에 일부 값이 누락된 행이 있습니다. 원본 파일을 확인하세요.")

    raw["수송일자"] = pd.to_datetime(raw["수송일자"], format="%Y-%m-%d", errors="raise")
    raw["역번호"] = pd.to_numeric(raw["역번호"], errors="raise").astype(int)
    for hour in HOURS:
        raw[hour] = pd.to_numeric(raw[hour], errors="raise").astype("int64")
    if (raw[HOURS].to_numpy() < 0).any():
        raise ValueError("시간대별 승하차 인원 중 음수 값이 있습니다.")
    if not raw["승하차구분"].isin(["승차", "하차"]).all():
        raise ValueError("승하차구분에 알 수 없는 값이 있습니다.")
    duplicates = int(raw.duplicated(KEYS + ["승하차구분"]).sum())
    if duplicates:
        raise ValueError(f"날짜-호선-역번호-승하차구분 중복 {duplicates}건")

    # 2025년에 역명이 바뀐 역도 '호선+역번호'가 같으면 동일 역으로 취급.
    name_count = raw.groupby(["호선", "역번호"])["역명"].nunique()
    latest_names = (
        raw.sort_values("수송일자")
        .drop_duplicates(["호선", "역번호"], keep="last")
        [["호선", "역번호", "역명"]]
        .copy()
    )
    quality = {
        "input_rows_including_empty": input_rows,
        "empty_rows_removed": input_rows - len(raw),
        "valid_rows": len(raw),
        "columns": len(raw.columns),
        "days": int(raw["수송일자"].nunique()),
        "first_day": str(raw["수송일자"].min().date()),
        "last_day": str(raw["수송일자"].max().date()),
        "line_station_ids": int(latest_names.shape[0]),
        "station_ids_with_name_change": int((name_count > 1).sum()),
        "duplicate_station_day_direction": duplicates,
    }
    raw["요일번호"] = raw["수송일자"].dt.dayofweek  # 월=0, 일=6
    raw["주말여부"] = raw["요일번호"] >= 5
    raw["하루합계"] = raw[HOURS].sum(axis=1)
    raw["출근합계"] = raw[["07-08시간대", "08-09시간대"]].sum(axis=1)
    raw["퇴근합계"] = raw[["18-19시간대", "19-20시간대"]].sum(axis=1)
    return raw, latest_names, quality


def make_daily_table(raw: pd.DataFrame, latest_names: pd.DataFrame):
    """같은 날짜·역의 승차 행과 하차 행을 하나로 합침."""
    base_cols = KEYS + ["하루합계", "출근합계", "퇴근합계"]
    boarding = raw.loc[raw["승하차구분"] == "승차", base_cols].rename(columns={
        "하루합계": "일일승차", "출근합계": "출근승차", "퇴근합계": "퇴근승차"
    })
    alighting = raw.loc[raw["승하차구분"] == "하차", base_cols].rename(columns={
        "하루합계": "일일하차", "출근합계": "출근하차", "퇴근합계": "퇴근하차"
    })
    daily = boarding.merge(alighting, on=KEYS, how="inner", validate="one_to_one")
    if len(daily) != len(boarding) or len(daily) != len(alighting):
        raise ValueError("승차/하차 행이 서로 맞지 않는 날짜·역이 있습니다.")
    daily = daily.merge(latest_names, on=["호선", "역번호"], validate="many_to_one")
    daily["평일주말"] = np.where(daily["수송일자"].dt.dayofweek < 5, "평일", "주말")
    daily["일일총량"] = daily["일일승차"] + daily["일일하차"]
    daily["출근총량"] = daily["출근승차"] + daily["출근하차"]
    daily["퇴근총량"] = daily["퇴근승차"] + daily["퇴근하차"]
    if (daily["일일총량"] <= 0).any():
        raise ValueError("일일총량이 0인 역/날짜가 있습니다. 집중도 계산 방식을 점검하세요.")

    # 한 날짜의 출근/퇴근 인원이 그날 전체 인원에서 차지하는 비율.
    daily["출근집중도"] = daily["출근총량"] / daily["일일총량"]
    daily["퇴근집중도"] = daily["퇴근총량"] / daily["일일총량"]
    # 하차가 더 많으면 양수, 승차가 더 많으면 음수. 0명인 경우 NaN으로 처리.
    daily["출근방향성"] = (daily["출근하차"] - daily["출근승차"]) / daily["출근총량"].replace(0, np.nan)
    # 달마다 패턴을 나중에 추가 분석할 수 있도록 월 파생 컬럼도 생성.
    daily["월"] = daily["수송일자"].dt.month
    daily = daily.sort_values(KEYS).reset_index(drop=True)
    return daily


def summarize_stations(daily: pd.DataFrame):
    """역별로 평일과 주말의 하루 평균(관측 일수 차이 보정)을 별도 계산."""
    periods = daily.groupby(STATION_KEYS + ["평일주말"], as_index=False).agg(
        관측일수=("수송일자", "nunique"),
        평균일일총량=("일일총량", "mean"),
        평균출근집중도=("출근집중도", "mean"),
        평균퇴근집중도=("퇴근집중도", "mean"),
        평균출근방향성=("출근방향성", "mean"),
        평균출근승차=("출근승차", "mean"),
        평균출근하차=("출근하차", "mean"),
    )
    weekday = periods.loc[periods["평일주말"] == "평일"].copy()
    # 비교 기준인 일평균 이용객 수는 '평일' 기준으로 일관되게 산출.
    weekday["이용규모그룹"] = pd.qcut(
        weekday["평균일일총량"], q=5, labels=["1(하위)", "2", "3", "4", "5(상위)"]
    ).astype(str)
    order = ["1(하위)", "2", "3", "4", "5(상위)"]
    # 가설 1: 이용 규모가 유사한 그룹 안에서 집중도 10~90백분위 차이 계산.
    group_rows = []
    for label in order:
        sub = weekday.loc[weekday["이용규모그룹"] == label]
        q10 = float(sub["평균출근집중도"].quantile(0.1))
        q90 = float(sub["평균출근집중도"].quantile(0.9))
        group_rows.append({
            "이용규모그룹": label, "역수": len(sub),
            "최소일평균승하차": float(sub["평균일일총량"].min()),
            "최대일평균승하차": float(sub["평균일일총량"].max()),
            "집중도10분위": q10, "집중도90분위": q90,
            "집중도90-10차이_pp": (q90 - q10) * 100,
        })
    group_stats = pd.DataFrame(group_rows)
    return periods, weekday, group_stats


def choose_comparable_pair(weekday: pd.DataFrame, metric: str, opposite: bool = False,
                           relative_volume_limit: float = 0.05, min_riders: int = 10000):
    """평균 이용 규모 차이가 5% 이내인 역 쌍 가운데 지표 대비가 큰 예시 선정.

    '대표 사례'는 가장 큰 차이를 보이는 선택 사례이므로 전체 평균이라고 해석하지 않는다.
    """
    subset = weekday.loc[weekday["평균일일총량"] >= min_riders].sort_values("평균일일총량")
    records = subset.to_dict("records")
    best_diff, best = -1.0, None
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            if b["평균일일총량"] > a["평균일일총량"] * (1 + relative_volume_limit):
                break
            if opposite and a[metric] * b[metric] >= 0:
                continue
            diff = abs(a[metric] - b[metric])
            if diff > best_diff:
                best_diff, best = diff, (a, b)
    if best is None:
        raise ValueError("이용 규모가 유사한 비교 역 쌍을 찾지 못했습니다.")
    return best[0], best[1], best_diff


def compute_hypotheses(daily, periods, weekday, group_stats):
    """가설별 기술통계 및 가설 3의 짝지은 역별 비교 검정 수행."""
    am_a, am_b, am_diff = choose_comparable_pair(weekday, "평균출근집중도")
    dir_a, dir_b, dir_diff = choose_comparable_pair(weekday, "평균출근방향성", opposite=True)
    # 가설 3: 같은 역의 평일/주말 평균을 한 행에 놓아 '짝비교'한다.
    paired = periods.pivot(
        index=STATION_KEYS, columns="평일주말",
        values=["평균출근집중도", "평균출근방향성", "평균퇴근집중도"]
    )
    paired.columns = [f"{col}_{day}" for col, day in paired.columns]
    paired = paired.reset_index()
    paired["출근집중도_평일빼기주말"] = paired["평균출근집중도_평일"] - paired["평균출근집중도_주말"]
    paired["방향성_평일빼기주말"] = paired["평균출근방향성_평일"] - paired["평균출근방향성_주말"]
    paired["방향우세유형전환"] = (
        (paired["평균출근방향성_평일"] > 0) != (paired["평균출근방향성_주말"] > 0)
    )
    # 평균을 낸 뒤 273개 역을 각각 하나의 관측 단위로 사용한다.
    am_test = stats.wilcoxon(
        paired["평균출근집중도_평일"], paired["평균출근집중도_주말"],
        alternative="two-sided", zero_method="wilcox"
    )
    dir_test = stats.wilcoxon(
        paired["평균출근방향성_평일"], paired["평균출근방향성_주말"],
        alternative="two-sided", zero_method="wilcox"
    )
    deltas = paired["출근집중도_평일빼기주말"].to_numpy()
    mean_diff = float(deltas.mean())
    ci = stats.t.interval(0.95, df=len(deltas) - 1, loc=mean_diff, scale=stats.sem(deltas))
    result = {
        "calculation_notes": {
            "time_morning": "07:00~09:00 (07-08, 08-09 두 컬럼 합계)",
            "time_evening": "18:00~20:00 (18-19, 19-20 두 컬럼 합계)",
            "weekday_definition": "월~금, 공휴일 별도 제외하지 않음",
            "daily_morning_ratio": "해당일 출근시간 승하차 합계 / 해당일 전체 승하차 합계",
            "morning_direction": "(출근시간 하차 - 승차) / (출근시간 하차 + 승차)",
            "station_aggregation": "역별 일별 지표를 먼저 계산한 뒤 평일/주말 평균",
            "test_unit": "역별 평균(273개 역), 날짜별 기록 전체를 독립 표본으로 취급하지 않음",
        },
        "h1": {
            "station_count": int(len(weekday)),
            "quintile_p90_p10_gap_percentage_points": [round(float(x), 4) for x in group_stats["집중도90-10차이_pp"]],
            "example_volume_match_tolerance_percent": 5.0,
            "example_a": station_for_json(am_a), "example_b": station_for_json(am_b),
            "example_morning_ratio_difference_percentage_points": float(am_diff * 100),
        },
        "h2": {
            "weekday_alighting_dominant_stations": int((weekday["평균출근방향성"] > 0).sum()),
            "weekday_boarding_dominant_stations": int((weekday["평균출근방향성"] < 0).sum()),
            "example_a": station_for_json(dir_a), "example_b": station_for_json(dir_b),
            "example_direction_index_difference": float(dir_diff),
        },
        "h3": {
            "station_count": int(len(paired)),
            "weekday_mean_morning_ratio": float(paired["평균출근집중도_평일"].mean()),
            "weekend_mean_morning_ratio": float(paired["평균출근집중도_주말"].mean()),
            "mean_paired_difference_percentage_points": mean_diff * 100,
            "median_paired_difference_percentage_points": float(np.median(deltas)) * 100,
            "paired_difference_mean_95ci_pp": [float(ci[0] * 100), float(ci[1] * 100)],
            "stations_weekday_ratio_greater": int((deltas > 0).sum()),
            "stations_direction_sign_changed": int(paired["방향우세유형전환"].sum()),
            "wilcoxon_morning_statistic": float(am_test.statistic),
            "wilcoxon_morning_p_value": float(am_test.pvalue),
            "wilcoxon_direction_statistic": float(dir_test.statistic),
            "wilcoxon_direction_p_value": float(dir_test.pvalue),
        },
    }
    return result, paired, (am_a, am_b), (dir_a, dir_b)


def station_for_json(row):
    return {
        "호선": str(row["호선"]), "역번호": int(row["역번호"]), "역명": str(row["역명"]),
        "평일일평균승하차량": round(float(row["평균일일총량"]), 2),
        "출근시간집중도": round(float(row["평균출근집중도"]), 6),
        "출근방향성지수": round(float(row["평균출근방향성"]), 6),
    }


def save_figure(path):
    plt.tight_layout(pad=1.6)
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_graphs(raw, weekday, group_stats, paired, examples_am, examples_dir, figure_dir):
    """보고서에서 바로 사용할 수 있는 PNG 그림 저장."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    group_order = ["1(하위)", "2", "3", "4", "5(상위)"]
    palette = ["#dceafa", "#b7d4f1", "#88b9df", "#5799ca", "#226f9c"]

    # 그림 1: 이용객 규모와 아침 집중도 관계 / 비교 역 표시
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, label in enumerate(group_order):
        sub = weekday[weekday["이용규모그룹"] == label]
        ax.scatter(sub["평균일일총량"], sub["평균출근집중도"] * 100,
                   s=29, color=palette[i], label=label, edgecolor="white", linewidth=0.3, alpha=.85)
    for r in examples_am:
        ax.scatter([r["평균일일총량"]], [r["평균출근집중도"] * 100],
                   s=125, facecolors="none", edgecolors="#D04444", linewidths=2.1, zorder=4)
        ax.annotate(f'{r["호선"]} {r["역명"]}', (r["평균일일총량"], r["평균출근집중도"] * 100),
                    xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("평일 일평균 승하차 인원 (명, 로그 축)")
    ax.set_ylabel("07~09시 승하차 집중도 (%)")
    ax.set_title("가설 1 | 이용객 규모가 비슷해도 출근시간 집중도는 다를까?")
    ax.grid(alpha=.18)
    ax.legend(title="이용 규모 5분위", loc="upper right", ncol=5, fontsize=8, title_fontsize=9)
    save_figure(figure_dir / "01_이용규모_vs_출근집중도.png")

    # 그림 2: 같은 이용 규모 그룹 내부 집중도 분포
    fig, ax = plt.subplots(figsize=(8.5, 5))
    samples = [weekday.loc[weekday["이용규모그룹"] == g, "평균출근집중도"].to_numpy() * 100 for g in group_order]
    box = ax.boxplot(samples, patch_artist=True, tick_labels=group_order, showmeans=True,
                     meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#444444", "markersize": 5})
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
    ax.set_xlabel("평일 일평균 승하차량 기준 5개 그룹")
    ax.set_ylabel("07~09시 집중도 (%)")
    ax.set_title("가설 1 | 이용 규모 그룹 내부의 집중도 차이")
    ax.grid(axis="y", alpha=.20)
    save_figure(figure_dir / "02_이용규모그룹별_집중도_상자그림.png")

    # 그림 3: 비슷한 이용객 수의 역 두 곳에서 시간대별 승차/하차 비교
    pairs = list(examples_am)
    raw_weekday = raw.loc[~raw["주말여부"]]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for ax, st in zip(axes, pairs):
        subset = raw_weekday.loc[(raw_weekday["호선"] == st["호선"]) & (raw_weekday["역번호"] == st["역번호"])]
        summary = subset.groupby("승하차구분")[HOURS].mean()
        x = np.arange(len(HOURS))
        ax.plot(x, summary.loc["승차"].to_numpy(), marker="o", ms=3, lw=1.8,
                color=COLORS["board"], label="승차")
        ax.plot(x, summary.loc["하차"].to_numpy(), marker="s", ms=3, lw=1.8,
                color=COLORS["alight"], label="하차")
        ax.axvspan(1.5, 3.5, color="#e0eaf6", alpha=.55, label="출근시간(07~09시)")
        ax.set_ylabel("평일 시간대별 평균 인원 (명)")
        ax.set_title(f'{st["호선"]} {st["역명"]} | 일평균 {st["평균일일총량"]:,.0f}명 / 아침 집중도 {st["평균출근집중도"]:.1%}')
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=.18)
    short_hours = ["~06", "06~07", "07~08", "08~09", "09~10", "10~11", "11~12", "12~13", "13~14",
                   "14~15", "15~16", "16~17", "17~18", "18~19", "19~20", "20~21", "21~22", "22~23", "23~24", "24~"]
    axes[-1].set_xticks(np.arange(len(HOURS)))
    axes[-1].set_xticklabels(short_hours, rotation=50, ha="right", fontsize=8)
    axes[-1].set_xlabel("시간대 (평일 평균)")
    fig.suptitle("가설 1 | 이용 규모가 유사한 두 역의 서로 다른 하루 패턴", fontsize=15, y=1.01)
    save_figure(figure_dir / "03_비슷한역_시간대별_승하차비교.png")

    # 그림 4: 출근시간 승차 우세/하차 우세 역 분포
    fig, ax = plt.subplots(figsize=(9, 5.3))
    direction = weekday["평균출근방향성"].to_numpy()
    ax.hist(direction, bins=np.linspace(-1, 1, 31), color="#669DCE", edgecolor="white")
    ax.axvline(0, color="#B54E4E", ls="--", lw=1.6)
    board_n = int((direction < 0).sum())
    alight_n = int((direction > 0).sum())
    ax.text(-.97, ax.get_ylim()[1] * .9, f"승차 우세 {board_n}역", fontsize=10)
    ax.text(.12, ax.get_ylim()[1] * .9, f"하차 우세 {alight_n}역", fontsize=10)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("출근 방향성 지수 (-1: 승차 우세, +1: 하차 우세)")
    ax.set_ylabel("역 개수")
    ax.set_title("가설 2 | 출근시간 승하차 방향성 지수 분포")
    ax.grid(axis="y", alpha=.15)
    save_figure(figure_dir / "04_출근시간_방향성_분포.png")

    # 그림 5: 같은 역에서 평일과 주말을 직접 비교
    fig, ax = plt.subplots(figsize=(7, 6))
    xx = paired["평균출근집중도_평일"].to_numpy() * 100
    yy = paired["평균출근집중도_주말"].to_numpy() * 100
    ax.scatter(xx, yy, color="#3D85BF", alpha=.65, s=30, edgecolor="white", lw=.3)
    hi = max(xx.max(), yy.max()) * 1.05
    ax.plot([0, hi], [0, hi], ls="--", color="#AF4040", label="평일 = 주말")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("평일 출근시간 집중도 (%)")
    ax.set_ylabel("주말 같은 시간대 집중도 (%)")
    ax.set_title("가설 3 | 같은 역의 평일과 주말 비교")
    ax.legend(loc="upper left")
    ax.grid(alpha=.18)
    save_figure(figure_dir / "05_평일_주말_출근집중도_짝비교.png")

    # 그림 6: 평일과 주말의 방향성 변화를 직관적으로 비교
    fig, ax = plt.subplots(figsize=(7.3, 6))
    diff = paired["방향우세유형전환"].astype(bool)
    for is_change, color, label in [(False, "#5A98BE", "우세 방향 유지"), (True, "#D07044", "우세 방향 변화")]:
        sub = paired.loc[diff == is_change]
        ax.scatter(sub["평균출근방향성_평일"], sub["평균출근방향성_주말"],
                   s=32 if not is_change else 48, alpha=.75, c=color, label=f"{label} ({len(sub)}역)")
    ax.axvline(0, color="#555555", lw=.85)
    ax.axhline(0, color="#555555", lw=.85)
    ax.plot([-1, 1], [-1, 1], ls="--", color="#999999", lw=.9)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("평일 출근 방향성 지수")
    ax.set_ylabel("주말 출근 방향성 지수")
    ax.set_title("가설 3 | 평일·주말 사이 승하차 우세 방향 변화")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=.12)
    save_figure(figure_dir / "06_평일_주말_방향성_변화.png")


def write_notes(results, quality, group_stats, path):
    """결과 정리 함수"""
    h1, h2, h3 = results["h1"], results["h2"], results["h3"]
    a, b = h1["example_a"], h1["example_b"]
    c, d = h2["example_a"], h2["example_b"]
    quintiles = "\n".join(
        f'| {r["이용규모그룹"]} | {int(r["역수"])} | {r["집중도90-10차이_pp"]:.2f} |'
        for _, r in group_stats.iterrows()
    )
    text = f"""# 분석 결과 요약 (실제 CSV 계산값)

## 데이터 및 전처리

- 데이터: 서울교통공사 2025년 일별 시간대별 승하차 인원, CP949 CSV
- 총 {quality['input_rows_including_empty']:,}행 중 완전히 빈 {quality['empty_rows_removed']}행 제거 후 **{quality['valid_rows']:,}행** 사용
- 날짜 {quality['days']}일, **{quality['line_station_ids']}개 호선·역번호 조합**, 일별 역 관측 {quality['valid_rows']//2:,}건
- **{quality['station_ids_with_name_change']}개 역번호에서 2025년 중 역명 변경**: 같은 역을 두 역으로 오인하지 않도록 호선+역번호를 식별자로 사용
- 평일은 월~금, 주말은 토~일로 구분. 공휴일은 평일(요일 기준)에 포함됨
- 역별 일평균 승하차량은 날짜당 (승차+하차)의 평균이며, 평일·주말은 별도로 평균냄

## 분석 지표

- **출근 집중도** = (07~08시 승차+하차 + 08~09시 승차+하차) ÷ 하루 총 승차+하차
- **퇴근 집중도** = (18~19시 승차+하차 + 19~20시 승차+하차) ÷ 하루 총 승차+하차
- **출근 방향성 지수** = (07~09시 하차 - 승차) ÷ (07~09시 하차 + 승차)
  - 양수 = 하차 우세, 음수 = 승차 우세, 0에 가까우면 비슷함

## 가설 1: 같은 규모 역의 출근 집중도 차이

이용 규모별 5분위 그룹에서 역별 출근 집중도 분포의 **90백분위 - 10백분위 차이**(단위: 퍼센트포인트)는 다음과 같다.

| 이용 규모 그룹 | 역 수 | 출근 집중도 90-10 백분위 차이(pp) |
|---|---:|---:|
{quintiles}

비교 역을 임의로 골라 수치가 비슷하게 보이게 한 것이 아니라, **일평균 1만 명 이상·이용량 차이 5% 이내**인 쌍 중 출근 집중도 차이가 가장 큰 역 쌍을 찾았다.

- {a['호선']} {a['역명']}: 일평균 **{a['평일일평균승하차량']:,.0f}명**, 출근 집중도 **{a['출근시간집중도']:.1%}**
- {b['호선']} {b['역명']}: 일평균 **{b['평일일평균승하차량']:,.0f}명**, 출근 집중도 **{b['출근시간집중도']:.1%}**
- 집중도 차이: **{h1['example_morning_ratio_difference_percentage_points']:.2f}%p**

이 사례는 차이가 가장 큰 쌍이므로 전체 역을 대표한다고 볼 수 없다. 그룹별 90-10백분위 범위를 함께 제시한다.

## 가설 2: 출근시간 승차 우세·하차 우세 역이 모두 있는가?

- **승차 우세 {h2['weekday_boarding_dominant_stations']}역**, **하차 우세 {h2['weekday_alighting_dominant_stations']}역** (평일 역별 평균 방향성 기준)
- 비슷한 이용 규모의 반대 방향성 사례:
  - {c['호선']} {c['역명']}: 일평균 {c['평일일평균승하차량']:,.0f}명, 방향성 {c['출근방향성지수']:+.3f}
  - {d['호선']} {d['역명']}: 일평균 {d['평일일평균승하차량']:,.0f}명, 방향성 {d['출근방향성지수']:+.3f}

이는 역별 **승하차 방향**이 다르다는 뜻이며, 거주지역·업무지역이라는 원인까지 이 자료만으로 단정하지 않는다.

## 가설 3: 같은 역에서 평일·주말 패턴이 다른가?

- 273개 역의 평일 평균 출근 집중도: **{h3['weekday_mean_morning_ratio']:.1%}**
- 273개 역의 주말 평균(같은 07~09시) 집중도: **{h3['weekend_mean_morning_ratio']:.1%}**
- 역별 (평일-주말) 평균 차이: **{h3['mean_paired_difference_percentage_points']:.2f}%p**, 95% 신뢰구간 **[{h3['paired_difference_mean_95ci_pp'][0]:.2f}, {h3['paired_difference_mean_95ci_pp'][1]:.2f}]%p**
- 평일 집중도가 주말보다 높은 역: **{h3['stations_weekday_ratio_greater']}개**
- 출근시간 승차/하차 우세 방향까지 뒤바뀐 역: **{h3['stations_direction_sign_changed']}개**
- Wilcoxon 부호순위 검정 (역별 평일/주말 출근집중도 평균의 쌍비교): **p = {h3['wilcoxon_morning_p_value']:.3e}**
- 방향성 지수 평일/주말 쌍비교 Wilcoxon: **p = {h3['wilcoxon_direction_p_value']:.3e}**

**가설 3의 해석:** 집중도에는 뚜렷한 차이가 있지만, 방향성 지수의 전체 역 차이는 통계적으로 확인되지 않았다(p > 0.05). 방향성이 바뀐 23개 역은 개별 사례로 설명할 수 있으며, 전체 역에서 공통적인 변화가 있었다고 일반화할 수 없다.

검정의 독립 관측 단위는 일별 수십만 레코드가 아니라 **273개의 역**이다. 매우 작은 p값은 두 조건 사이의 차이에 대한 통계적 근거이지만, 원인·인과관계까지 밝히는 것은 아니다.

## 제안서 대비 결과 해석 및 한계

- 가설 1~2는 관측된 차이와 사례로 검토하는 **기술적·탐색적 분석**이다. "모든 역 간 차이가 통계적으로 유의하다"고 주장하지 않는다.
- 가설 3은 같은 역을 평일/주말로 짝지어 **Wilcoxon 부호순위 검정**을 수행했다.
- 표본 전체가 서울교통공사 관할 1~8호선 자료이므로 서울 모든 철도 운영기관/노선으로 일반화하지 않는다.
- 승하차인원은 역사 내 이동·승객 집중 패턴을 설명하지만 실제 객차 내부의 혼잡률은 아니다.
- 요일 기준 평일에는 공휴일이 포함되며, 2025년 한 해의 관측 결과다.
- 출근 집중도는 역별 **일별 비율의 평균**이다. 따라서 연간 누적 인원으로 구한 비율과 수치가 조금 다를 수 있다.

## 그래프 선택 제안

- 가설 1: `01_이용규모_vs_출근집중도.png` + `03_비슷한역_시간대별_승하차비교.png`
- 가설 2: `04_출근시간_방향성_분포.png`
- 가설 3: `05_평일_주말_출근집중도_짝비교.png` + `06_평일_주말_방향성_변화.png`
"""
    path.write_text(text, encoding="utf-8")


def run(input_file: Path, out_dir: Path):
    setup_korean_font()
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    raw, latest_names, quality = load_data(input_file)
    daily = make_daily_table(raw, latest_names)
    periods, weekday, groups = summarize_stations(daily)
    results, paired, example_am, example_dir = compute_hypotheses(daily, periods, weekday, groups)

    # 원본 데이터는 유지하고, 재현 가능한 가공 데이터와 최종 요약값을 따로 저장한다.
    daily.to_csv(tables_dir / "station_daily.csv", index=False, encoding="utf-8-sig")
    periods.to_csv(tables_dir / "station_period_summary.csv", index=False, encoding="utf-8-sig")
    weekday.to_csv(tables_dir / "weekday_station_summary.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(tables_dir / "h1_volume_quintiles.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(tables_dir / "h3_weekday_weekend_pair.csv", index=False, encoding="utf-8-sig")
    (out_dir / "data_quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "analysis_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_graphs(raw, weekday, groups, paired, example_am, example_dir, figs_dir)
    write_notes(results, quality, groups, out_dir / "분석결과.md")

    print("\n[데이터 검증]")
    print(f"유효 레코드 {quality['valid_rows']:,}행 / {quality['days']}일 / {quality['line_station_ids']}개 역 식별자")
    print(f"빈 행 {quality['empty_rows_removed']}개 제거 / 이름 변경 역번호 {quality['station_ids_with_name_change']}개")
    print("\n[가설 1] 비슷한 규모 역의 출근 집중도")
    a, b = results["h1"]["example_a"], results["h1"]["example_b"]
    print(f"{a['호선']} {a['역명']} {a['출근시간집중도']:.1%} vs {b['호선']} {b['역명']} {b['출근시간집중도']:.1%}")
    print(f"차이 {results['h1']['example_morning_ratio_difference_percentage_points']:.2f}%p")
    print("\n[가설 2] 출근 시간 승하차 방향성")
    print(f"승차 우세 {results['h2']['weekday_boarding_dominant_stations']}역 / 하차 우세 {results['h2']['weekday_alighting_dominant_stations']}역")
    print("\n[가설 3] 평일 vs 주말")
    h3 = results["h3"]
    print(f"평일 집중도 {h3['weekday_mean_morning_ratio']:.1%} / 주말 {h3['weekend_mean_morning_ratio']:.1%}")
    print(f"짝비교 Wilcoxon p={h3['wilcoxon_morning_p_value']:.3e}")
    print(f"\n완료: {out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="서울교통공사 승하차 패턴 프로젝트")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="원본 CSV 경로")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="결과 저장 폴더")
    args = parser.parse_args()
    run(args.data, args.output)


if __name__ == "__main__":
    main()
