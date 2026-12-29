"""타자가 스윙했을 때 헛스윙일 확률을 예측하는 모델 (던지기 직전 정보만).

검증 방법과 과정은 존 안 확률 모델과 같다 (train_pitch_zone.py). 다른 점:
- 대상: 스윙한 투구만 (헛스윙·파울·타격). 번트 시도는 뺀다. "스윙한다면"의 조건부 확률이고, 스윙할지는 예측하지 않는다.
- 이력 피처: 투수가 끌어낸 헛스윙 비율, 타자의 헛스윙 비율 (스윙 대비, 그 날짜 이전 경기만).
- 지표: 투수의 (실제 헛스윙률 - 상황·타자로 본 기대)를 season_pitcher_whiff에 저장한다. 스윙 150개 이상만.

    python train_pitch_whiff.py
"""
import sys

from train_pitch_zone import Task, main

WHIFF = Task("pitch_whiff", "whiff", "whiff", "season_pitcher_whiff", min_n=150, only="swing")

if __name__ == "__main__":
    sys.exit(main(WHIFF))
