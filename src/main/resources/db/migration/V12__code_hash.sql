-- 그 결과를 만든 파이프라인 코드의 해시 (pipeline/db.py의 code_hash). 지금 코드와 다르면 건너뛰지 않고 다시 처리한다.
-- NULL은 V12 전의 기록이라 어떤 코드로 만들었는지 모른다는 뜻이고, 다시 처리한다.
ALTER TABLE ingest_runs ADD COLUMN code_hash CHAR(64) NULL AFTER file_sha256;
ALTER TABLE pipeline_step_runs ADD COLUMN code_hash CHAR(64) NULL AFTER note;
