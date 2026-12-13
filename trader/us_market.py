"""미국 지수(S&P 500, 나스닥 종합, 나스닥 100) 일별 종가 — 한국투자증권 해외지수 기간별 시세 API

backtest/data/us/<코드>.csv (date, close) 에 쌓고, 빠진 날만 받는다 (한 번 호출에 최근 100일치).
처음에는 2021-01-01부터 받는다.
"""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent.parent / 'backtest' / 'data' / 'us'
INDEXES = {'SPX': 'S&P 500', 'COMP': '나스닥 종합', 'NDX': '나스닥 100'}
FIRST = date(2021, 1, 1)


def _fetch(client, code, start, end):
    """start~end 사이 일봉. 100개씩 끊어 오므로 끝에서부터 거슬러 받는다"""
    rows = {}
    while end >= start:
        d = client._get('/uapi/overseas-price/v1/quotations/inquire-daily-chartprice', 'FHKST03030100',
                        {'FID_COND_MRKT_DIV_CODE': 'N', 'FID_INPUT_ISCD': code,
                         'FID_INPUT_DATE_1': f'{start:%Y%m%d}', 'FID_INPUT_DATE_2': f'{end:%Y%m%d}',
                         'FID_PERIOD_DIV_CODE': 'D'})
        got = [(r['stck_bsop_date'], float(r['ovrs_nmix_prpr'])) for r in d.get('output2') or []
               if r.get('stck_bsop_date') and r.get('ovrs_nmix_prpr')]
        if not got:
            break
        rows.update(got)
        end = pd.Timestamp(min(k for k, _ in got)).date() - timedelta(days=1)
    return rows


def update(client):
    """세 지수를 어제까지 받아 저장하고 {코드: 종가 Series} 를 돌려준다"""
    DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for code in INDEXES:
        path = DIR / f'{code}.csv'
        s = pd.read_csv(path, index_col='date', parse_dates=True)['close'] if path.exists() else pd.Series(dtype=float)
        start = s.index[-1].date() + timedelta(days=1) if len(s) else FIRST
        new = _fetch(client, code, start, date.today())
        new = {k: v for k, v in new.items() if k < f'{date.today():%Y%m%d}'}   # 한국 날짜로 오늘 것은 장중일 수 있어 뺀다
        if new:
            add = pd.Series({pd.Timestamp(k): v for k, v in new.items()})
            s = pd.concat([s, add]) if len(s) else add
            s = s[~s.index.duplicated(keep='last')].sort_index()
            s.index.name = 'date'
            s.rename('close').to_frame().to_csv(path)
        out[code] = s
    return out
