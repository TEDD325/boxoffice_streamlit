"""월별 박스오피스 CSV 28개를 읽고 검증하는 Streamlit 앱.

실행: streamlit run app.py
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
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

    # 실제 202506 원본은 개봉일 100개가 Excel 날짜 일련번호입니다.
    # 다른 달에 등장하는 83편의 개봉일과 대조해 변환 기준을 확인했습니다.
    excel_mask = months.eq("202506") & text.str.fullmatch(r"[0-9]{5}", na=False)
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


def main() -> None:
    st.set_page_config(page_title="월별 박스오피스 데이터 확인", page_icon="🎬", layout="wide")
    st.title("월별 박스오피스 데이터 확인")
    st.caption("2024년 1월부터 2026년 4월까지, 28개 월별 CSV에 실린 영화의 관객 수와 데이터 품질을 확인합니다.")

    with st.expander("원본 18개 열의 뜻"):
        st.dataframe(
            pd.DataFrame(COLUMN_INFO, columns=["열 이름", "뜻", "설명", "원본 값 예시"]),
            hide_index=True, width="stretch", height=380,
        )
        st.caption("새로 붙이는 YEAR_MONTH는 파일 이름 끝에서 가져온 6자리 기준 연월입니다. 예: 202401")

    controls, refresh = st.columns([4, 1])
    with controls:
        drop_empty = st.checkbox(
            "완전히 빈 원본 행 제외", value=False,
            help="원본 18개 열이 모두 빈 행만 제외합니다. 기본값은 원본의 모든 행 유지입니다.",
        )
    with refresh:
        if st.button("원본 다시 불러오기", width="stretch"):
            load_all_months.clear()

    try:
        with st.spinner("28개 CSV를 읽고 있습니다. 첫 실행에는 잠시 시간이 걸릴 수 있습니다."):
            all_raw, files, fetched_at = load_all_months()
    except DataLoadError as error:
        st.error("28개 파일을 모두 읽지 못했습니다. 아래 오류를 확인하고 원본 다시 불러오기를 눌러 주세요.")
        show_file_report(error.report)
        st.stop()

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
        st.write("4. 202506의 5자리 날짜에만 확인된 엑셀 일련번호 변환을 적용합니다.")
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


if __name__ == "__main__":
    main()
