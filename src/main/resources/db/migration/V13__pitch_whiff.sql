-- 헛스윙 확률 모델의 투수 지표. pipeline/train_pitch_whiff.py가 만든다. 계산 방식은 season_pitcher_zone(V11)과 같다.
-- actual - expected: 같은 상황·같은 타자를 상대로 보통 투수보다 헛스윙을 얼마나 더(덜) 끌어냈는지.
CREATE TABLE season_pitcher_whiff (
  season           SMALLINT NOT NULL,
  pitcher_id       BIGINT   NOT NULL,
  swings           INT      NOT NULL COMMENT '상대 타자의 스윙 수, 번트 제외 (150개 이상만 저장)',
  actual           DOUBLE   NOT NULL COMMENT '실제 헛스윙률 (헛스윙 / 스윙)',
  expected         DOUBLE   NOT NULL COMMENT '상황과 타자로 본 기대 헛스윙률 (스윙별 예측의 평균)',
  model_version_id INT      NOT NULL,
  PRIMARY KEY (season, pitcher_id),
  CONSTRAINT fk_spw_person FOREIGN KEY (pitcher_id) REFERENCES people (id),
  CONSTRAINT fk_spw_model FOREIGN KEY (model_version_id) REFERENCES model_versions (id) ON DELETE CASCADE
);
