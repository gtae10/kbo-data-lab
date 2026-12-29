"""다음 시즌 선수 성적 예측 (타석당 비율).

방법 (Marcel 방식의 단순화): 최근 3시즌을 최신일수록 크게 가중하고, 표본이 적으면 리그 평균 쪽으로 당긴다.
    예측 = 직전 시즌 리그 평균 + 합(w_i * (선수 합계 - 리그 비율 * 타석)) / (합(w_i * 타석) + k)
- 시즌마다 그 시즌 리그 평균과의 차이로 계산해서 리그 수준 변화를 뺀다. 나이는 데이터에 없어 쓰지 않는다.
- 고르기(SELECT): w와 k는 2024·2025를 맞히는 오차로만 고른다. 확인(CONF): 2026에서 한 번만 채점한다.
- 비교 기준 둘: 직전 시즌 값 그대로, 직전 시즌 리그 평균.
- 리그 평균보다 확실히 나은(선수 단위 재표집 95% 구간이 0보다 큰) 항목만 저장한다. 나머지는 지표 파일에만 남긴다.
- 대상: 직전 시즌 타석(투수는 상대 타석) 100 이상. 다음 시즌에도 100타석 이상 나온 선수로만 채점하므로
  "뛴다면 어느 정도일지"의 예측이고, 출전 여부와 출전량은 예측하지 않는다.

    python next_season.py
"""
import json
import sys

import numpy as np
import pandas as pd

from db import HERE, connect, require_tables
from load_pitches import GAMES_PER_SEASON
from predictions import insert_many, save_model_version, version_of

SELECT, CONF = (2024, 2025), 2026
MIN_PA = 100
WEIGHTS = ((1, 0, 0), (1, .4, 0), (1, .6, .3), (1, .8, .6), (1, 1, 1))
K_GRID = (50, 100, 200, 400, 800, 1600, 3200)
BOOT = 3000
# wOBA 가중치는 MLB에서 흔히 쓰는 근사값. 선수끼리 비교하는 용도라 KBO 값으로 다시 구하지 않았다.
WOBA = ("0.69 * bb + 0.72 * hbp + 0.89 * (h - doubles - triples - hr) + 1.27 * doubles + 1.62 * triples + 2.1 * hr")
ROLES = {
    "BATTER": (f"SELECT season, batter_id id, pa n, so, bb, hr, {WOBA} woba FROM season_batting", ("so", "bb", "hr", "woba")),
    "PITCHER": ("SELECT season, pitcher_id id, bf n, so, bb, hr, runs FROM season_pitching", ("so", "bb", "hr", "runs")),
}


def load(conn, sql):
    with conn.cursor() as cur:
        cur.execute(sql)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description]).astype(float).astype(
            {"season": int, "id": int})


def totals(df, stat):
    """(선수 x 시즌 합계, 선수 x 시즌 타석, 시즌별 리그 비율)"""
    x, n = (df.pivot(index="id", columns="season", values=c).fillna(0) for c in (stat, "n"))
    return x, n, x.sum() / n.sum()


def project(x, n, league, target, weights, k):
    """target 시즌 예측. target 이전 시즌만 쓴다."""
    num = den = 0
    for lag, w in enumerate(weights, 1):
        season = target - lag
        if season in x.columns:
            num = num + w * (x[season] - league[season] * n[season])
            den = den + w * n[season]
    return league[target - 1] + num / (den + k)


def errors(x, n, target, pred):
    m = (n[target] >= MIN_PA) & (n[target - 1] >= MIN_PA)
    return (x[target][m] / n[target][m] - pred[m]).abs().to_numpy(), n[target][m].to_numpy()


def choose(x, n, league):
    def loss(recipe):
        return np.mean([np.average(e, weights=w) for e, w in
                        (errors(x, n, t, project(x, n, league, t, *recipe)) for t in SELECT)])
    return min(((w, k) for w in WEIGHTS for k in K_GRID), key=loss)


def confirm(x, n, league, recipe):
    last = x[CONF - 1] / n[CONF - 1].where(n[CONF - 1] > 0)
    preds = {"model": project(x, n, league, CONF, *recipe), "last": last,
             "league": pd.Series(league[CONF - 1], index=n.index)}
    err = {}
    for name, p in preds.items():
        err[name], w = errors(x, n, CONF, p)
    idx = np.random.default_rng(0).integers(0, len(w), (BOOT, len(w)))
    out = {"players": len(w), "mae": {name: round(float(np.average(e, weights=w)), 5) for name, e in err.items()}}
    for base in ("last", "league"):
        gain = ((err[base] - err["model"]) * w)[idx].sum(axis=1) / w[idx].sum(axis=1)
        out[f"gain_vs_{base}_95ci"] = [round(float(v), 5) for v in np.percentile(gain, [2.5, 97.5])]
    return out


def last_complete_season(conn):
    """진행 중인 시즌은 '직전 시즌'으로 쓰지 않는다."""
    with conn.cursor() as cur:
        cur.execute("SELECT MAX(season) FROM (SELECT season FROM games WHERE league = 'KBO' AND source_game_id IS NOT NULL "
                    "GROUP BY season HAVING COUNT(*) = %s) s", (GAMES_PER_SEASON,))
        return cur.fetchone()[0]


def save(conn, params, metrics, rows):
    version = version_of(json.dumps([params, metrics], sort_keys=True).encode())
    try:
        mid = save_model_version(conn, "next_season", "SEASON", version, params, metrics)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM season_projections")
        insert_many(conn, "INSERT INTO season_projections VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [(*r, mid) for r in rows])
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return mid


def main():
    conn = connect()
    require_tables(conn, "season_batting", "season_pitching", "season_projections")
    base = last_complete_season(conn)
    if base is None or base < CONF:
        print(f"{CONF} 시즌이 끝난 데이터가 없어 예측하지 않습니다", file=sys.stderr)
        return 1
    recipes, metrics, rows = {}, {}, []
    for role, (sql, stats) in ROLES.items():
        df = load(conn, sql)
        for stat in stats:
            x, n, league = totals(df, stat)
            recipe = choose(x, n, league)
            m = confirm(x, n, league, recipe)
            m["stored"] = m["gain_vs_league_95ci"][0] > 0
            key = f"{role.lower()}_{stat}"
            recipes[key], metrics[key] = {"weights": recipe[0], "k": recipe[1]}, m
            print(f"{key:13} {recipe} 오차 {m['mae']} 개선 구간: 작년 그대로 {m['gain_vs_last_95ci']}, "
                  f"리그 평균 {m['gain_vs_league_95ci']}{'' if m['stored'] else ' → 저장 안 함'}")
            if m["stored"]:
                pred = project(x, n, league, base + 1, *recipe)
                rows += [(base + 1, role, int(i), stat, float(pred[i]), float(x[base][i] / n[base][i]),
                          float(league[base]), m["mae"]["model"]) for i in n.index[n[base] >= MIN_PA]]
    params = {"select": SELECT, "confirm": CONF, "min_pa": MIN_PA, "recipes": recipes}
    mid = save(conn, params, metrics, rows)
    (HERE / "artifacts" / "next_season_metrics.json").write_text(
        json.dumps({"recipes": recipes, "confirm_2026": metrics}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: 모델 {mid}, {base + 1} 시즌 예측 {len(rows):,}행")
    return 0


if __name__ == "__main__":
    sys.exit(main())
