"""월별 박스오피스 CSV 28개를 읽고 검증하는 Streamlit 앱.

실행: streamlit run app.py
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from math import log10
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE_URL = (
    "https://raw.githubusercontent.com/greatsong/modudata/main/"
    "data/boxoffice_monthly/"
)
FILE_PREFIX = "KC_KOBIS_BOX_OFFIC_MOVIE_INFO_"
MONTHS = tuple(p.strftime("%Y%m") for p in pd.period_range("2024-01", "2026-04", freq="M"))
YEAR_MONTH = "YEAR_MONTH"

# 순서는 실제 CSV의 18개 열 순서와 같습니다.
COLUMN_INFO = [
    ("NO", "순번", "파일 안의 순번 또는 순위. 영화 고유 ID가 아닙니다.", "1"),
    ("MOVIE_NM", "영화명", "영화 제목입니다.", "위시"),
    ("DRCTR_NM", "감독명", "여러 감독이 있으면 쉼표로 구분될 수 있습니다.", "크리스 벅,폰 비라선손"),
    ("MAKR_NM", "제작사명", "영화를 제작한 회사입니다.", "(주)케이퍼필름"),
    ("INCME_CMPNY_NM", "수입사명", "해외 영화를 수입한 회사입니다.", "월트디즈니컴퍼니코리아 유한책임회사"),
    ("DISTB_CMPNY_NM", "배급사명", "영화를 배급한 회사입니다.", "(주)씨제이이엔엠"),
    ("OPN_DE", "개봉일", "YYYYMMDD 형식의 8자리 날짜입니다.", "20240103"),
    ("MOVIE_TY_NM", "영화 유형명", "원자료의 영화 유형입니다.", "개봉영화"),
    ("MOVIE_STLE_NM", "영화 형식명", "장편, 옴니버스 등 영화의 형식입니다.", "장편"),
    ("NLTY_NM", "국적명", "영화의 제작 국가입니다.", "미국"),
    ("TOT_SCRN_CO", "총 스크린 수", "원자료가 집계한 스크린 수입니다. 단위는 개입니다.", "1421.00000"),
    ("SALES_PRICE", "전국 매출액", "해당 월의 전국 매출액입니다. 단위는 원입니다.", "12946267193.00000"),
    ("VIEWNG_NMPR_CO", "전국 관객 수", "해당 월의 전국 관객 수입니다. 단위는 명입니다.", "1356390.00000"),
    ("SEOUL_SALES_PRICE", "서울 매출액", "해당 월의 서울 지역 매출액입니다. 단위는 원입니다.", "3464581802.00000"),
    ("SEOUL_VIEWNG_NMPR_CO", "서울 관객 수", "해당 월의 서울 지역 관객 수입니다. 단위는 명입니다.", "348634.00000"),
    ("GENRE_NM", "장르명", "영화의 장르입니다.", "애니메이션"),
    ("GRAD_NM", "관람 등급", "관람 가능한 연령에 관한 등급입니다.", "전체관람가"),
    ("MOVIE_SDIV_NM", "영화 세부 구분", "일반영화, 독립/예술영화 등으로 구분합니다.", "일반영화"),
]
SOURCE_COLUMNS = [item[0] for item in COLUMN_INFO]
LABELS = {item[0]: item[1] for item in COLUMN_INFO} | {YEAR_MONTH: "기준 연월"}
NUMERIC_COLUMNS = [
    "NO", "TOT_SCRN_CO", "SALES_PRICE", "VIEWNG_NMPR_CO",
    "SEOUL_SALES_PRICE", "SEOUL_VIEWNG_NMPR_CO",
]


class DataLoadError(RuntimeError):
    """파일 일부가 누락되면 부분 결과를 전체 결과로 보여 주지 않습니다."""

    def __init__(self, report: pd.DataFrame):
        super().__init__("요청한 28개 파일을 모두 읽지 못했습니다.")
        self.report = report


def extract_year_month(filename: str) -> str:
    """반복문의 값 대신 실제 파일 이름 끝에서 연월을 추출합니다."""
    match = re.fullmatch(r"KC_KOBIS_BOX_OFFIC_MOVIE_INFO_(\d{6})\.csv", filename)
    if not match:
        raise ValueError(f"파일 이름 형식을 확인해 주세요: {filename}")
    year_month = match.group(1)
    datetime.strptime(year_month, "%Y%m")
    return year_month


def download_csv(url: str) -> bytes:
    """일시적인 접속 오류는 한 번 재시도합니다."""
    request = Request(url, headers={"User-Agent": "boxoffice-streamlit/1.0"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=25) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 1:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt == 1:
                raise
        time.sleep(0.5)
    raise RuntimeError("CSV 다운로드를 완료하지 못했습니다.")


def parse_csv(content: bytes) -> tuple[pd.DataFrame, str]:
    """개봉일과 혼합 숫자 형식을 보존하기 위해 우선 문자열로 읽습니다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            frame = pd.read_csv(
                BytesIO(content), encoding=encoding, dtype="string",
                keep_default_na=False, skip_blank_lines=False,
            )
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("UTF-8 또는 CP949로 CSV를 읽을 수 없습니다.")

    if len(frame.columns) != 18 or set(frame.columns) != set(SOURCE_COLUMNS):
        raise ValueError(f"기대했던 18개 열과 다릅니다: {list(frame.columns)}")
    frame = frame.loc[:, SOURCE_COLUMNS]
    # 제목이나 회사명 내부의 쉼표와 공백은 그대로 두고 빈 셀만 통일합니다.
    frame = frame.replace(r"^\s*$", pd.NA, regex=True)
    return frame, encoding


def load_one_month(year_month: str) -> tuple[pd.DataFrame | None, dict]:
    filename = f"{FILE_PREFIX}{year_month}.csv"
    url = BASE_URL + filename
    report = {
        "연월": year_month, "파일명": filename, "원본 행 수": pd.NA,
        "완전 빈 행 수": pd.NA, "내용 있는 행 수": pd.NA,
        "상태": "실패", "오류": "", "인코딩": "", "원본 URL": url,
    }
    try:
        frame, encoding = parse_csv(download_csv(url))
        empty_rows = int(frame.isna().all(axis=1).sum())
        report.update({
            "원본 행 수": len(frame), "완전 빈 행 수": empty_rows,
            "내용 있는 행 수": len(frame) - empty_rows,
            "상태": "성공", "인코딩": encoding,
        })
        # 빈 행 여부는 연월을 붙이기 전에 계산해야 합니다.
        filename_from_url = urlparse(url).path.rsplit("/", 1)[-1]
        frame[YEAR_MONTH] = pd.Series(
            extract_year_month(filename_from_url), index=frame.index, dtype="string"
        )
        return frame, report
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, pd.errors.ParserError) as error:
        report["오류"] = str(error)
        return None, report


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_months() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """연월순, 원본 행 순서를 유지해 28개 파일을 합칩니다."""
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(load_one_month, MONTHS))
    file_report = pd.DataFrame([report for _, report in results])
    if file_report["상태"].ne("성공").any():
        # 예외는 캐시하지 않으므로 다음 실행에서 실패한 로드를 재시도할 수 있습니다.
        raise DataLoadError(file_report)
    merged = pd.concat([frame for frame, _ in results], ignore_index=True)
    fetched_at = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y/%m/%d %H:%M:%S")
    return merged, file_report, fetched_at


def clean_numeric(series: pd.Series) -> pd.Series:
    """쉼표와 공백만 지우고 소수점, 부호는 보존합니다."""
    text = series.astype("string").str.replace(r"[,\s]+", "", regex=True)
    text = text.mask(text.eq(""))
    values = pd.to_numeric(text, errors="coerce").astype("Float64")
    return values.mask(values.isin([float("inf"), float("-inf")]))


def parse_yyyymmdd(text: pd.Series) -> pd.Series:
    """원문이 정확히 여덟 자리이고 달력에 있는 날짜인지 확인합니다."""
    eight_digits = text.str.fullmatch(r"[0-9]{8}", na=False)
    return pd.to_datetime(text.where(eight_digits), format="%Y%m%d", errors="coerce")


def clean_release_dates(series: pd.Series, months: pd.Series) -> tuple[pd.Series, int]:
    """유효한 날짜를 검사한 뒤 최종 결과를 YYYYMMDD 문자열로 반환합니다."""
    text = series.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    parsed = parse_yyyymmdd(text)
    result = parsed.dt.strftime("%Y%m%d").astype("string")

    # 5자리 숫자는 사용자가 지정한 Excel 날짜 기준으로 변환합니다.
    excel_mask = text.str.fullmatch(r"[0-9]{5}", na=False)
    if excel_mask.any():
        serials = pd.to_numeric(text.loc[excel_mask], errors="coerce").astype("int64")
        excel_dates = pd.to_datetime(serials, unit="D", origin="1899-12-30", errors="coerce")
        result.loc[excel_mask] = excel_dates.dt.strftime("%Y%m%d").astype("string")
    return result, int(result.loc[excel_mask].notna().sum())


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """정제된 표와 열별 결측값 보고서를 함께 만듭니다."""
    cleaned = raw.copy()
    for column in NUMERIC_COLUMNS:
        cleaned[column] = clean_numeric(raw[column])
    # 순번이 정수일 때만 정수형을 사용합니다. 소수값을 잘라내지 않습니다.
    if cleaned["NO"].dropna().mod(1).eq(0).all():
        cleaned["NO"] = cleaned["NO"].astype("Int64")
    cleaned["OPN_DE"], excel_count = clean_release_dates(raw["OPN_DE"], raw[YEAR_MONTH])

    total = len(cleaned)
    missing_report = pd.DataFrame({
        "열 이름": cleaned.columns,
        "뜻": [LABELS[c] for c in cleaned.columns],
        "자료형": [str(cleaned[c].dtype) for c in cleaned.columns],
        "원본 빈 값 수": [int(raw[c].isna().sum()) for c in cleaned.columns],
        "변환 실패 수": [int((raw[c].notna() & cleaned[c].isna()).sum()) for c in cleaned.columns],
        "정제 후 빈 값 수": [int(cleaned[c].isna().sum()) for c in cleaned.columns],
        "빈 값 비율 (%)": [float(cleaned[c].isna().mean() * 100) if total else float("nan") for c in cleaned.columns],
    })
    return cleaned, missing_report, excel_count


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def date_quality(raw_dates: pd.Series, cleaned_dates: pd.Series) -> pd.DataFrame:
    rows = []
    for stage, dates in (("정제 전", raw_dates), ("정제 후", cleaned_dates)):
        missing = int(dates.isna().sum())
        invalid = int(parse_yyyymmdd(dates).isna().sum())
        rows.append({
            "개봉일 검사 시점": stage,
            "8자리 유효 날짜가 아닌 행 (결측 포함)": invalid,
            "날짜가 빈 행": missing,
            "값이 있지만 유효하지 않은 행": invalid - missing,
        })
    return pd.DataFrame(rows)


def monthly_tables(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = cleaned.groupby(YEAR_MONTH, sort=True)
    monthly = pd.DataFrame(index=pd.Index(MONTHS, name=YEAR_MONTH))
    monthly["전국 관객 수 합계"] = grouped["VIEWNG_NMPR_CO"].sum(min_count=1)
    monthly["국적 값 종류 수"] = grouped["NLTY_NM"].nunique(dropna=True).reindex(MONTHS, fill_value=0)
    first = cleaned.loc[cleaned["NO"].eq(1)]
    monthly["1위 영화"] = first.groupby(YEAR_MONTH)["MOVIE_NM"].agg(
        lambda names: " · ".join(names.dropna().unique())
    ).replace("", pd.NA)
    monthly = monthly.reset_index()

    hundredth = cleaned.loc[cleaned["NO"].eq(100), [YEAR_MONTH, "MOVIE_NM", "VIEWNG_NMPR_CO"]]
    detail = monthly.merge(hundredth, on=YEAR_MONTH, how="left", validate="one_to_many")
    detail = detail.rename(columns={
        YEAR_MONTH: "연월", "MOVIE_NM": "100위 영화", "VIEWNG_NMPR_CO": "100위 전국 관객 수",
    })
    return monthly, detail[["연월", "전국 관객 수 합계", "1위 영화", "국적 값 종류 수", "100위 영화", "100위 전국 관객 수"]]


def show_monthly_results(cleaned: pd.DataFrame) -> None:
    monthly, detail = monthly_tables(cleaned)
    labels = [f"{month[:4]}-{month[4:]}" for month in monthly[YEAR_MONTH]]
    fig = go.Figure(go.Bar(
        x=labels, y=monthly["전국 관객 수 합계"].to_list(),
        customdata=monthly["1위 영화"].fillna("기록 없음").to_list(),
        marker_color="#166B66",
        hovertemplate="<b>%{x}</b><br>전국 관객 수 합계 %{y:,~f}명<br>1위 영화 %{customdata}<extra></extra>",
    ))
    fig.update_xaxes(title_text="연월", type="category", categoryorder="array",
                     categoryarray=labels, nticks=12, automargin=True)
    fig.update_yaxes(title_text="전국 관객 수 (명)", tickformat=",", rangemode="tozero", automargin=True)
    fig.update_layout(height=370, margin=dict(l=8, r=12, t=8, b=8), bargap=0.22)
    st.subheader("월별 전국 관객 수 합계")
    st.caption("월별 파일에 실린 모든 순위의 전국 관객 수를 더했습니다. 막대에 마우스를 올리면 합계와 원본 순위 1위 영화가 보입니다.")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.subheader("월별 국적 값 종류 수와 100위 영화")
    st.caption("국적은 빈 값을 제외하고 서로 다른 원본 표기 수를 셉니다. 1위와 100위는 각 파일의 순위(NO)를 따릅니다. 관객 수 단위는 명입니다.")
    st.dataframe(detail, hide_index=True, width="stretch", height=320,
                 column_config={col: st.column_config.NumberColumn(format="localized")
                                for col in ["전국 관객 수 합계", "100위 전국 관객 수"]})


def show_file_report(report: pd.DataFrame) -> None:
    display = ["연월", "파일명", "원본 행 수", "완전 빈 행 수", "내용 있는 행 수"]
    if "사용 행 수" in report:
        display.append("사용 행 수")
    display += ["상태", "오류", "원본 URL"]
    st.dataframe(
        report.loc[:, display], hide_index=True, width="stretch", height=420,
        column_config={"원본 URL": st.column_config.LinkColumn("원본 CSV", display_text="열기")},
    )


MOVIE_KEYS = ["MOVIE_NM", "OPN_DE"]
MOVIE_LABELS = {
    "MOVIE_NM": "영화명", "OPN_DE": "개봉일",
    "release_month": "개봉 연월", "first_seen": "최초 관측 연월",
    "last_seen": "마지막 관측 연월", "first_audience": "첫 달 관객 수",
    "final_audience": "최종 관객 수", "first_days": "첫 달 일수",
    "observed_months": "등장 개월 수", "opening_screens": "개봉월 스크린 수",
    "seoul_audience": "관측 서울 관객 수 합계", "sales": "관측 전국 매출액 합계",
    "seoul_sales": "관측 서울 매출액 합계",
    "GENRE_NM": "장르", "NLTY_NM": "국적", "GRAD_NM": "등급",
    "DISTB_CMPNY_NM": "배급사", "MOVIE_SDIV_NM": "구분",
    "has_opening_month": "개봉월 관측 있음",
    "november_affected": "2025년 11월이 개봉 첫째·둘째 달",
    "outside_window": "개봉월이 관측 범위 밖",
}


def movie_count(frame: pd.DataFrame) -> int:
    return len(frame.dropna(subset=MOVIE_KEYS).drop_duplicates(MOVIE_KEYS))


def aggregate_movies(monthly: pd.DataFrame) -> pd.DataFrame:
    """영화명과 정제된 개봉일을 키로 삼고, 월별 관객 수를 합산합니다."""
    valid = monthly.dropna(subset=MOVIE_KEYS).sort_values(YEAR_MONTH, kind="stable")
    if valid.duplicated(MOVIE_KEYS + [YEAR_MONTH]).any():
        raise ValueError("같은 영화명·개봉일·연월의 기록이 중복되어 있습니다. 월별 원본을 확인해 주세요.")
    grouped = valid.groupby(MOVIE_KEYS, sort=True)
    movies = grouped.agg(
        first_seen=(YEAR_MONTH, "min"), last_seen=(YEAR_MONTH, "max"),
        observed_months=(YEAR_MONTH, "nunique"),
    )
    sums = grouped[["VIEWNG_NMPR_CO", "SEOUL_VIEWNG_NMPR_CO", "SALES_PRICE", "SEOUL_SALES_PRICE"]].sum(min_count=1)
    movies = movies.join(sums.rename(columns={
        "VIEWNG_NMPR_CO": "final_audience", "SEOUL_VIEWNG_NMPR_CO": "seoul_audience",
        "SALES_PRICE": "sales", "SEOUL_SALES_PRICE": "seoul_sales",
    }))
    opening = valid.loc[valid[YEAR_MONTH].eq(valid["OPN_DE"].str[:6])].set_index(MOVIE_KEYS)
    movies = movies.join(opening[["VIEWNG_NMPR_CO", "TOT_SCRN_CO"]].rename(columns={
        "VIEWNG_NMPR_CO": "first_audience", "TOT_SCRN_CO": "opening_screens",
    }))
    movies["has_opening_month"] = movies.index.isin(opening.index)
    metadata = ["GENRE_NM", "NLTY_NM", "GRAD_NM", "DISTB_CMPNY_NM", "MOVIE_SDIV_NM"]
    # 개봉월을 우선합니다. 별도 관측 목록에만 쓰일 영화는 최초 관측 행으로 보완합니다.
    representative = pd.concat([opening.reset_index(), valid]).drop_duplicates(MOVIE_KEYS).set_index(MOVIE_KEYS)
    movies = movies.join(representative[metadata]).reset_index()
    dates = parse_yyyymmdd(movies["OPN_DE"])
    movies["release_month"] = dates.dt.strftime("%Y%m").astype("string")
    movies["first_days"] = dates.dt.days_in_month - dates.dt.day + 1
    movies["november_affected"] = movies["release_month"].isin(["202510", "202511"])
    movies["outside_window"] = ~movies["release_month"].between(MONTHS[0], MONTHS[-1])
    columns = list(MOVIE_LABELS)
    return movies.loc[:, columns].sort_values(
        ["final_audience", "MOVIE_NM", "OPN_DE"], ascending=[False, True, True], kind="stable"
    ).reset_index(drop=True)


def prepare_training(raw: pd.DataFrame) -> dict:
    """요청한 순서로 행과 영화 단위의 제외 내역을 계산합니다."""
    cleaned_all, _, _ = prepare_data(raw)
    stages = []

    def record(label, frame, removed_rows=0, removed_movies=0, converted=0, archived=0, archived_rows=0):
        stages.append({
            "단계": label, "제외한 행 수": removed_rows, "제외한 영화 수": removed_movies,
            "날짜 변환 행 수": converted, "별도 보관 영화 수": archived, "별도 보관 월별 기록 수": archived_rows,
            "남은 월별 기록 수": len(frame), "남은 영화 수": movie_count(frame),
        })

    record("원본", cleaned_all)
    empty = raw[SOURCE_COLUMNS].isna().all(axis=1)
    nonempty = cleaned_all.loc[~empty]
    record("1. 완전 빈 원본 행 제거", nonempty, removed_rows=int(empty.sum()),
           removed_movies=movie_count(cleaned_all) - movie_count(nonempty))
    over100 = nonempty["NO"].gt(100).fillna(False)
    top100 = nonempty.loc[~over100]
    record("2. 순위 100 초과 제거", top100, removed_rows=int(over100.sum()),
           removed_movies=movie_count(nonempty) - movie_count(top100))
    _, excel_count = clean_release_dates(raw.loc[top100.index, "OPN_DE"], raw.loc[top100.index, YEAR_MONTH])
    record("3. 엑셀 개봉일 변환", top100, converted=excel_count)

    keys = pd.MultiIndex.from_frame(top100[MOVIE_KEYS])
    april_keys = pd.MultiIndex.from_frame(top100.loc[top100[YEAR_MONTH].eq(MONTHS[-1]), MOVIE_KEYS])
    affected = top100["OPN_DE"].str[:6].isin(["202510", "202511"])
    exclude_november = affected & ~keys.isin(april_keys)
    removed_november = top100.loc[exclude_november]
    retained = top100.loc[~exclude_november]
    record("4. 11월 영향 영화 제외·4월 관측 예외", retained,
           removed_rows=len(removed_november), removed_movies=movie_count(removed_november))

    invalid_identity = retained[MOVIE_KEYS].isna().any(axis=1)
    valid = retained.loc[~invalid_identity]
    if invalid_identity.any():
        record("5. 영화명·개봉일 확인 불가 기록 제외", valid, removed_rows=int(invalid_identity.sum()))
    movies = aggregate_movies(valid)
    record("5. 영화별 한 행으로 통합", valid)
    april = movies.loc[movies["last_seen"].eq(MONTHS[-1])].copy()
    candidates = movies.loc[~movies["last_seen"].eq(MONTHS[-1])].copy()
    excluded = []
    november_list = aggregate_movies(removed_november)
    excluded.append(november_list.assign(reason="2025년 11월이 개봉 첫째·둘째 달"))

    def movie_stage(label, remaining, removed, archive=False):
        remaining_keys = pd.MultiIndex.from_frame(remaining[MOVIE_KEYS])
        remaining_rows = valid.loc[pd.MultiIndex.from_frame(valid[MOVIE_KEYS]).isin(remaining_keys)]
        removed_rows = int(removed["observed_months"].sum())
        record(label, remaining_rows, removed_rows=0 if archive else removed_rows,
               removed_movies=0 if archive else len(removed), archived=len(removed) if archive else 0,
               archived_rows=removed_rows if archive else 0)

    movie_stage("5. 2026년 4월 관측 목록 보관", candidates, april, archive=True)
    outside = candidates.loc[candidates["outside_window"]]
    candidates = candidates.loc[~candidates["outside_window"]]
    excluded.append(outside.assign(reason="개봉월이 202401~202604 범위 밖"))
    movie_stage("5. 개봉월 범위 밖 영화 제외", candidates, outside)
    late = candidates.loc[~candidates["has_opening_month"]]
    training = candidates.loc[candidates["has_opening_month"]].copy()
    excluded.append(late.assign(reason="개봉월보다 늦게 처음 관측"))
    movie_stage("5. 개봉월 관측 누락 영화 제외", training, late)
    movie_stage("6. 최종 학습표", training, training.iloc[:0])
    return {
        "training": training.reset_index(drop=True), "april": april.reset_index(drop=True),
        "stages": pd.DataFrame(stages), "monthly": top100,
        "excluded": pd.concat(excluded, ignore_index=True),
        "invalid_identity": retained.loc[invalid_identity], "excel_count": excel_count,
    }


def movie_display(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=MOVIE_LABELS | {"reason": "제외 사유"})


def audience_scatter(training: pd.DataFrame) -> tuple[go.Figure, pd.DataFrame, int]:
    values = training[["first_audience", "final_audience"]].replace(
        [float("inf"), float("-inf")], pd.NA
    )
    positive = values.gt(0).fillna(False).all(axis=1)
    points = training.loc[positive].copy()
    points["audience_ratio"] = points["final_audience"] / points["first_audience"]
    highlighted = points.loc[points["final_audience"].gt(3_000_000)].sort_values(
        ["audience_ratio", "final_audience", "MOVIE_NM", "OPN_DE"],
        ascending=[False, False, True, True], kind="stable",
    ).head(5)
    other = points.loc[~points.index.isin(highlighted.index)]
    hover_columns = ["MOVIE_NM", "OPN_DE", "first_days", "audience_ratio"]
    hover = (
        "<b>%{customdata[0]}</b><br>개봉일 %{customdata[1]}"
        "<br>첫 달 일수 %{customdata[2]}일"
        "<br>첫 달 관객 수 %{x:,~f}명<br>최종 관객 수 %{y:,~f}명"
        "<br>최종 / 첫 달 %{customdata[3]:.2f}배<extra></extra>"
    )
    fig = go.Figure(go.Scatter(
        x=other["first_audience"].to_list(), y=other["final_audience"].to_list(),
        customdata=other[hover_columns].to_numpy().tolist(), hovertemplate=hover,
        mode="markers", marker=dict(size=7, color="#8CA6AD", opacity=0.6),
        showlegend=False,
    ))
    colors = ["#0072B2", "#D55E00", "#009E73", "#8B5FBF", "#B35A00"]
    offsets = [(-95, -45), (-65, 45), (-20, -85), (70, -50), (100, 0)]
    for (_, row), color, (ax, ay) in zip(highlighted.iterrows(), colors, offsets):
        fig.add_trace(go.Scatter(
            x=[row["first_audience"]], y=[row["final_audience"]],
            customdata=[[row[column] for column in hover_columns]], hovertemplate=hover,
            mode="markers", marker=dict(size=12, color=color, line=dict(width=1, color="white")),
            showlegend=False,
        ))
        fig.add_annotation(
            x=log10(row["first_audience"]), y=log10(row["final_audience"]),
            text=row["MOVIE_NM"], ax=ax, ay=ay, arrowhead=0, arrowwidth=1,
            arrowcolor=color, font=dict(size=13, color=color),
            bgcolor="rgba(255,255,255,0.92)", borderpad=3,
        )
    fig.update_xaxes(title_text="첫 달 관객 수 (명 · 로그 눈금)", type="log",
                     tickformat=",", automargin=True)
    fig.update_yaxes(title_text="최종 관객 수 (명 · 로그 눈금)", type="log",
                     tickformat=",", automargin=True)
    fig.update_layout(height=560, margin=dict(l=12, r=24, t=48, b=12), hovermode="closest")
    return fig, highlighted, int((~positive).sum())


def show_training(result: dict) -> None:
    training, april = result["training"], result["april"]
    st.subheader("영화별 학습표")
    total, median, million = st.columns(3)
    total.metric("최종 학습표 영화 수", f"{len(training):,}편")
    median_value = training["final_audience"].median()
    median.metric("최종 관객 수 중앙값", "자료 없음" if pd.isna(median_value) else f"{median_value:,.1f}명")
    million.metric("최종 관객 수 100만 명 이상", f"{int(training['final_audience'].ge(1_000_000).sum()):,}편")
    st.caption("최종 관객 수는 순위 100 이내로 남은 월별 파일에서 해당 영화가 등장한 모든 달의 관객 수 합계입니다.")
    st.subheader("첫 달 관객 수와 최종 관객 수")
    scatter, highlighted, unplottable = audience_scatter(training)
    st.caption(
        f"학습표 {len(training):,}편 중 두 관객 수가 양수인 {len(training) - unplottable:,}편을 표시합니다. "
        f"최종 관객 수 300만 명 초과 영화 가운데 최종 / 첫 달 관객 수 배율이 큰 {len(highlighted)}편에 이름과 색을 표시했습니다."
    )
    st.plotly_chart(scatter, width="stretch", config={"displaylogo": False}, key="audience_scatter")
    if unplottable:
        st.caption(f"관객 수가 0 이하이거나 결측인 {unplottable:,}편은 로그 산점도 표시에서 제외됩니다.")
    st.subheader("단계별 처리 결과")
    st.dataframe(result["stages"], hide_index=True, width="stretch")
    st.caption(
        "남은 영화 수는 영화명과 정제된 개봉일이 같은 기록을 한 편으로 셉니다. "
        "4월 관측 목록을 보관한 뒤의 남은 수는 학습 후보 기준입니다."
    )
    st.info(
        f"엑셀 날짜 일련번호 {result['excel_count']:,}개를 1899년 12월 30일 기준으로 변환했습니다. "
        "2025년 11월이 개봉 첫째·둘째 달인 영화는 2025년 10월 또는 11월 개봉작으로 판정했습니다."
    )
    st.subheader("학습표 상위 10편")
    preview = ["MOVIE_NM", "OPN_DE", "first_audience", "final_audience", "first_days", "observed_months", "opening_screens"]
    st.caption("최종 관객 수가 많은 순서입니다. 첫 달 관객 수는 개봉월의 관측값이며, 첫 달 일수에는 개봉일 당일을 포함합니다.")
    st.dataframe(movie_display(training[preview].head(10)), hide_index=True, width="stretch")
    with st.expander("학습표 전체 보기"):
        st.dataframe(movie_display(training), hide_index=True, width="stretch", height=480)
    st.subheader("2026년 4월 관측 목록")
    st.write(f"{len(april):,}편을 별도로 보관했습니다. 관측 기간의 마지막 달에 기록이 있으며, 실제 상영 지속 여부는 이 자료만으로 확정할 수 없습니다.")
    st.caption("개봉월 범위·개봉월 관측 여부·11월 영향 여부도 함께 표시합니다. 해당 조건과 겹치는 영화도 이 목록에 보관합니다.")
    st.dataframe(movie_display(april), hide_index=True, width="stretch", height=320)
    with st.expander("제외 영화와 집계 기준"):
        st.write("스크린 수는 개봉월 값, 서울 관객 수와 매출액은 관측된 모든 달의 합계입니다. 장르·국적·등급·배급사·구분은 개봉월 행을 사용합니다.")
        st.write("4월 관측 목록에서 개봉월 기록이 없으면 첫 달 관객 수와 개봉월 스크린 수는 빈 값으로 두고, 분류 정보는 최초 관측 행을 사용합니다.")
        st.dataframe(movie_display(result["excluded"]), hide_index=True, width="stretch", height=320)
        if not result["invalid_identity"].empty:
            st.write("영화명 또는 개봉일을 확인할 수 없어 집계에서 제외한 기록")
            st.dataframe(result["invalid_identity"], hide_index=True, width="stretch")
    a, b, c = st.columns(3)
    for column, label, frame, filename in (
        (a, "영화별 학습표 CSV", movie_display(training), "training_movies.csv"),
        (b, "4월 관측 목록 CSV", movie_display(april), "april_202604_movies.csv"),
        (c, "단계별 처리 결과 CSV", result["stages"], "preparation_stages.csv"),
    ):
        column.download_button(label, to_csv_bytes(frame), file_name=filename,
                               mime="text/csv", on_click="ignore", width="stretch")


def show_raw_view(all_raw: pd.DataFrame, files: pd.DataFrame, fetched_at: str) -> None:
    st.caption("이 화면의 그래프와 검증 표는 원본 전체를 기준으로 합니다. 학습표의 단계별 제거 결과는 영화별 학습표 탭에서 확인할 수 있습니다.")
    with st.expander("원본 18개 열의 뜻"):
        st.dataframe(
            pd.DataFrame(COLUMN_INFO, columns=["열 이름", "뜻", "설명", "원본 값 예시"]),
            hide_index=True, width="stretch", height=380,
        )
    drop_empty = st.checkbox(
        "완전히 빈 원본 행 제외", value=False,
        help="원본 검증 화면의 표시와 다운로드에 적용합니다. 학습표는 항상 빈 행과 순위 100 초과 행을 제거합니다.",
    )

    empty_mask = all_raw[SOURCE_COLUMNS].isna().all(axis=1)
    raw = all_raw.loc[~empty_mask] if drop_empty else all_raw
    files = files.copy()
    files["사용 행 수"] = files["내용 있는 행 수"] if drop_empty else files["원본 행 수"]
    cleaned, missing_report, excel_count = prepare_data(raw)
    if len(cleaned) != int(files["사용 행 수"].sum()):
        st.error("파일별 행 수 합계와 합친 표의 행 수가 다릅니다.")
        st.stop()

    st.subheader("합친 표의 크기")
    a, b, c, d = st.columns(4)
    a.metric("읽은 파일", f"{len(files)} / {len(MONTHS)}개")
    b.metric("합친 표의 행 수", f"{len(cleaned):,}")
    c.metric("합친 표의 열 수", f"{len(cleaned.columns)}")
    d.metric("원본의 완전 빈 행", f"{int(empty_mask.sum()):,}")
    mode = "완전히 빈 원본 행 제외" if drop_empty else "원본의 모든 행 유지"
    st.caption(f"현재 기준: {mode}. 연월순, 각 파일의 원본 행 순서를 유지합니다. 원본 조회: {fetched_at} (한국 시간)")

    show_monthly_results(cleaned)

    st.subheader("빈 행·순위·개봉일 검사")
    blanks, ranks = st.columns(2)
    blanks.metric("현재 표의 완전 빈 원본 행", f"{int(empty_mask.loc[raw.index].sum()):,}행")
    ranks.metric("순위 100 초과", f"{int(cleaned['NO'].gt(100).sum()):,}행")
    st.caption("빈 행은 연월을 붙이기 전 원본 18개 열이 전부 빈 행입니다. 아래 날짜 검사는 현재 표의 행을 기준으로 합니다.")
    st.dataframe(date_quality(raw["OPN_DE"], cleaned["OPN_DE"]), hide_index=True, width="stretch")
    st.caption(
        "유효한 개봉일은 숫자 8자리로 적은 실제 날짜입니다. 정제 전에는 CSV의 날짜 표기를 그대로 검사하고, "
        f"정제 후에는 2025년 6월의 엑셀 날짜 {excel_count:,}개를 YYYYMMDD로 바꾼 결과를 검사합니다."
    )

    different = files.loc[files["원본 행 수"].ne(100), "연월"].tolist()
    if different:
        st.warning(
            f"100행이 아닌 파일이 {len(different)}개 있습니다: {', '.join(different)}. "
            f"원본 합계는 {len(all_raw):,}행이고, 완전히 빈 행은 {int(empty_mask.sum()):,}행입니다. "
            "순번이 100을 넘는 영화도 원본 그대로 포함합니다."
        )

    st.subheader("파일별 행 수")
    show_file_report(files)
    st.caption(f"파일별 사용 행 수의 합계 {int(files['사용 행 수'].sum()):,}행 = 합친 표 {len(cleaned):,}행")

    st.subheader("합친 표의 앞 다섯 행")
    st.dataframe(cleaned.head(5), hide_index=True, width="stretch")
    st.caption("18개 원본 열과 YEAR_MONTH를 함께 표시합니다. 표를 가로로 이동하면 오른쪽 열을 볼 수 있습니다.")

    st.subheader("열별 빈 값의 비율")
    st.caption(
        "빈 값 비율 = 정제 후 해당 열의 빈 값 수 ÷ 현재 합친 표의 행 수 × 100. "
        "공백만 있는 셀도 빈 값으로 계산하고, 0은 빈 값으로 계산하지 않습니다."
    )
    st.dataframe(
        missing_report, hide_index=True, width="stretch", height=710,
        column_config={"빈 값 비율 (%)": st.column_config.NumberColumn(format="%.2f%%")},
    )
    invalid_count = int(missing_report["변환 실패 수"].sum())
    if invalid_count:
        st.warning(f"숫자 또는 날짜로 변환하지 못한 값 {invalid_count:,}개를 빈 값으로 표시했습니다. 열별 변환 실패 수를 확인해 주세요.")
    else:
        st.success("숫자와 날짜 변환에 실패한 값이 없습니다.")
    if excel_count:
        st.info(
            f"202506 파일의 개봉일 {excel_count:,}개는 엑셀 날짜 일련번호를 YYYYMMDD로 변환했습니다. "
            "예: 하이파이브의 45807은 20250530입니다."
        )

    with st.expander("숫자와 날짜 처리 방법"):
        st.write("1. 모든 열을 문자열로 읽고, 빈 셀과 공백만 있는 셀을 빈 값으로 통일합니다.")
        st.write("2. 매출액, 관객 수, 스크린 수, 순번에서 쉼표와 공백을 제거한 뒤 숫자형으로 바꿉니다. 소수점은 보존합니다.")
        st.write("3. 개봉일은 실제로 존재하는 날짜인지 검사하고, 8자리 YYYYMMDD 문자열로 저장합니다.")
        st.write("4. 5자리 숫자 날짜는 1899년 12월 30일 기준 엑셀 일련번호로 변환합니다.")
        st.write("5. 같은 영화가 여러 달에 등장해도 월별 기록이므로 중복 제거하지 않습니다.")
        st.write("6. 빈 값은 0으로 채우지 않습니다. 변환 실패는 별도로 집계합니다.")

    with st.expander("합친 표 전체 보기"):
        st.dataframe(cleaned, hide_index=True, width="stretch", height=500)

    st.subheader("결과 내려받기")
    suffix = "nonempty" if drop_empty else "all_rows"
    a, b, c = st.columns(3)
    a.download_button(
        "합친 표 CSV", to_csv_bytes(cleaned),
        file_name=f"boxoffice_202401_202604_{suffix}.csv", mime="text/csv",
        on_click="ignore", width="stretch",
    )
    b.download_button(
        "파일별 행 수 CSV", to_csv_bytes(files),
        file_name=f"file_row_counts_{suffix}.csv", mime="text/csv",
        on_click="ignore", width="stretch",
    )
    c.download_button(
        "빈 값 비율 CSV", to_csv_bytes(missing_report),
        file_name=f"missing_values_{suffix}.csv", mime="text/csv",
        on_click="ignore", width="stretch",
    )
    st.caption("CSV는 UTF-8 BOM으로 저장합니다. 엑셀에서도 한글을 읽을 수 있습니다.")
    st.markdown(
        "원본: [제공된 GitHub CSV](" + BASE_URL + FILE_PREFIX + "202401.csv) / "
        "[문화빅데이터플랫폼 KOBIS 박스오피스 영화정보]"
        "(https://www.bigdata-culture.kr/bigdata/user/data_market/detail.do?id=9d00dd80-4a54-11eb-af9a-4b03f0a582d6)"
    )


def main() -> None:
    st.set_page_config(page_title="박스오피스 영화별 학습표", page_icon="🎬", layout="wide")
    st.title("박스오피스 영화별 학습표")
    st.caption("2024년 1월부터 2026년 4월까지 월별 CSV 28개를 정리합니다.")
    if st.button("원본 다시 불러오기"):
        load_all_months.clear()
    try:
        with st.spinner("28개 CSV를 읽고 있습니다."):
            raw, files, fetched_at = load_all_months()
    except DataLoadError as error:
        st.error("28개 파일을 모두 읽지 못했습니다. 파일별 오류를 확인하고 다시 불러와 주세요.")
        show_file_report(error.report)
        st.stop()

    training_tab, raw_tab = st.tabs(["영화별 학습표", "원본 검증과 월별 그래프"])
    with training_tab:
        try:
            result = prepare_training(raw)
            show_training(result)
        except ValueError as error:
            st.error(str(error))
    with raw_tab:
        show_raw_view(raw, files, fetched_at)


if __name__ == "__main__":
    main()
