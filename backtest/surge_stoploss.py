"""급등·연속 상승에 사고, 급락·손절에 파는 로직

    python backtest/surge_stoploss.py

규칙 (결과를 보기 전에 고정)
    대상     : 시가총액 상위 100 보통주 (신호일 기준, 그날 거래된 종목)
    사는 조건: 그날 +5% 이상 올랐거나, 3거래일 연속 올랐다 (종가 기준) → 다음 거래일 종가에 산다
               빈자리보다 후보가 많으면 최근 3거래일 수익률이 높은 순
    파는 조건: 산 다음 날부터, 그날 -5% 이상 빠졌거나, 산 가격보다 STOP 이상 떨어졌다 → 그날 종가에 판다
    보유     : 최대 10종목, 살 때마다 그 시점 전체 자산의 1/10 (복리)
    비용     : 실매매와 같음 (수수료 0.015%x2, 슬리피지 0.05%x2, 매도세 0.20%)
    손절폭 STOP: 3% (제안 그대로), 비교용 5%, 8%
    기간     : 2022년 1월부터 (다른 백테스트와 같음)

통과 기준 (STOP 3% 기준, 모두)
    1. 연수익률이 기본 로직(120일 모멘텀 10종목)보다 높다
    2. 최대낙폭이 기본 로직보다 5%p 넘게 깊지 않다
    3. 앞 절반, 뒤 절반 모두 코스피보다 연수익률이 높다
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config  # noqa: E402
import momentum as M  # noqa: E402
import regime_strategies as RS  # noqa: E402

FEE, SLIP, TAX = config.FEE_RATE, config.SLIPPAGE, config.STOCK_SELL_TAX
K, SURGE, DROP = 10, 0.05, -0.05
STOPS = [0.03, 0.05, 0.08]


def simulate(P, stop):
    dates, traded, r = P['dates'], P['traded'], P['r']
    start = max(dates.searchsorted(pd.Timestamp(RS.START)), RS.FIRST)
    up = (r > 0) & traded
    up3 = up & up.shift(1, fill_value=False) & up.shift(2, fill_value=False)
    surge = (r >= SURGE) & traded
    ret3 = P['cum'] - P['cum'].shift(3)                 # 로그 3일 수익률 (순위용)
    signal = (up3 | surge) & P['in_uni']
    buy_cost, sell_keep = (1 + SLIP) * (1 + FEE), (1 - SLIP) * (1 - FEE - TAX)
    cash, hold, equity, trades, pending = 1.0, {}, {}, [], []

    def sell(tk, day, why):
        nonlocal cash
        h = hold.pop(tk)
        proceeds = h['value'] * sell_keep
        cash += proceeds
        trades.append({'ret': proceeds / h['paid'] - 1, 'days': dates.get_loc(day) - h['i'], 'why': why})

    for p in range(start, len(dates)):
        day = dates[p]
        for tk, h in list(hold.items()):
            col = h['col']
            if not traded.iat[p, col]:
                if P['last_seen'][tk] < day:
                    sell(tk, day, '시세없음')
                continue
            d = r.iat[p, col]
            h['value'] *= 1 + d
            h['gross'] *= 1 + d
            if d <= DROP:
                sell(tk, day, '하루 급락')
            elif h['gross'] <= 1 - stop:
                sell(tk, day, '손절')
        for tk in pending:                           # 어제 신호 → 오늘 종가 매수
            if len(hold) >= K:
                break
            col = P['tickers'].get_loc(tk)
            if tk in hold or not traded.iat[p, col]:
                continue
            eq = cash + sum(h['value'] for h in hold.values())
            amount = min(eq / K, cash)
            if amount <= 0:
                break
            cash -= amount
            hold[tk] = {'col': col, 'value': amount / buy_cost, 'paid': amount, 'gross': 1.0, 'i': p}
        equity[day] = cash + sum(h['value'] for h in hold.values())
        sig = signal.iloc[p]
        cands = ret3.iloc[p][sig[sig].index].dropna().sort_values(ascending=False)
        pending = [t for t in cands.index if t not in hold][:K]
    return pd.Series(equity), pd.DataFrame(trades)


def main():
    panel, kospi = M.load()
    P = M.prepare(panel, kospi)
    base, _ = RS.simulate(P, lambda p: RS.make_logics(P)['기본'])
    days = base.index
    split = days[len(days) // 2]
    k = kospi.reindex(days)
    weeks = len(days) / 5

    def stats(eq):
        a, b = eq[eq.index <= split], eq[eq.index >= split]
        return RS.cagr(eq), RS.mdd(eq), RS.cagr(a), RS.cagr(b)

    rows = []
    for name, eq, tr in [('기본 로직 (비교)', base, None), ('코스피 (비교)', k, None)] + \
            [(f'급등 매수 · 손절 {int(s * 100)}%', *simulate(P, s)) for s in STOPS]:
        c, m, a, b = stats(eq)
        row = {'전략': name, '연수익률(%)': c * 100, '최대낙폭(%)': m * 100, '앞절반(%)': a * 100, '뒷절반(%)': b * 100}
        if tr is not None and len(tr):
            row.update({'주당매도': len(tr) / weeks, '평균보유(일)': tr['days'].mean(),
                        '종목승률(%)': (tr['ret'] > 0).mean() * 100, '거래당평균(%)': tr['ret'].mean() * 100,
                        '손절비율(%)': (tr['why'] == '손절').mean() * 100,
                        '급락매도비율(%)': (tr['why'] == '하루 급락').mean() * 100})
        rows.append(row)
        print(f'완료 {name}', flush=True)
    res = pd.DataFrame(rows).set_index('전략')
    bs, ks = stats(base), stats(k)
    s3 = res.loc['급등 매수 · 손절 3%']
    ok = (s3['연수익률(%)'] > bs[0] * 100 and s3['최대낙폭(%)'] >= bs[1] * 100 - 5
          and s3['앞절반(%)'] > ks[2] * 100 and s3['뒷절반(%)'] > ks[3] * 100)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(f'\n기간 {days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d} ({len(days)}거래일), 앞/뒤 구분 {split:%Y-%m-%d}\n')
    print(res.round(2).fillna('').to_string())
    print(f'\n판정 (손절 3%) : {"O" if ok else "X"}')
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    res.round(3).to_csv(out / 'surge_stoploss.csv', encoding='utf-8-sig')


if __name__ == '__main__':
    main()
