-- 다음 시즌 선수 성적 예측. pipeline/next_season.py가 만든다.
ALTER TABLE model_versions
  MODIFY kind ENUM('PREGAME', 'INGAME', 'PITCH', 'SEASON') NOT NULL
  COMMENT '경기 전 / 경기 중 타석별 / 투구 단위 / 다음 시즌 예측';

CREATE TABLE season_projections (
  target_season    SMALLINT    NOT NULL COMMENT '예측하는 시즌',
  role             ENUM('BATTER', 'PITCHER') NOT NULL,
  person_id        BIGINT      NOT NULL,
  stat             VARCHAR(10) NOT NULL COMMENT 'so, bb, hr(타석당 비율), woba',
  value            DOUBLE      NOT NULL,
  previous_value   DOUBLE      NOT NULL COMMENT '직전 시즌 실제 값',
  league           DOUBLE      NOT NULL COMMENT '직전 시즌 리그 평균',
  typical_error    DOUBLE      NOT NULL COMMENT '확인 시즌의 평균 절대 오차',
  model_version_id INT         NOT NULL,
  PRIMARY KEY (target_season, role, person_id, stat),
  CONSTRAINT fk_sproj_person FOREIGN KEY (person_id) REFERENCES people (id),
  CONSTRAINT fk_sproj_model FOREIGN KEY (model_version_id) REFERENCES model_versions (id) ON DELETE CASCADE
);
