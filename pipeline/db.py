"""프로젝트 루트 .env의 접속 정보로 MySQL에 연결한다. 단계들이 같이 쓰는 코드 해시도 여기 있다."""
import ast
import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import pymysql

HERE = Path(__file__).resolve().parent


def load_env(path=HERE.parent / ".env"):
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return {**env, **os.environ}


def parse_jdbc_url(url):
    m = re.match(r"jdbc:mysql://([^:/]+)(?::(\d+))?/([^?]+)", url)
    if not m:
        raise ValueError("DB_URL이 jdbc:mysql://호스트:포트/DB 형식이 아닙니다")
    return m[1], int(m[2] or 3306), m[3]


def connect(**override):
    env = load_env()
    host, port, database = parse_jdbc_url(env["DB_URL"])
    args = dict(host=host, port=port, database=database, user=env["DB_USERNAME"],
                password=env["DB_PASSWORD"], charset="utf8mb4", autocommit=False)
    conn = pymysql.connect(**{**args, **override})
    with conn.cursor() as cur:
        # 시즌별 병렬 적재에서 DELETE의 갭 락이 서로를 막지 않게 한다.
        cur.execute("SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED")
    return conn


@lru_cache(maxsize=None)   # 실행 중에 파일을 고쳐도 한 프로세스 안에서는 같은 값
def code_hash(script, root=HERE):
    """스크립트와 그것이 import하는 같은 폴더 모듈 전체의 SHA-256. 결과를 만든 코드가 바뀌었는지 볼 때 쓴다.

    구문 트리로 계산해서 주석·빈 줄·줄바꿈 문자(CRLF)만 바뀌면 값이 같다.
    라이브러리와 Python 자체의 코드는 보지 않는다. Python 버전이 바뀌면 값이 달라질 수 있다(한 번 더 처리할 뿐이다).
    """
    trees, todo = {}, [Path(script).stem]
    while todo:
        name = todo.pop()
        path = root / f"{name}.py"
        if name in trees or not path.exists():
            continue
        trees[name] = tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):   # 함수 안에서 하는 import도 포함
            if isinstance(node, ast.Import):
                todo += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                todo.append(node.module)
    dump = "\n".join(f"{name} {ast.dump(trees[name])}" for name in sorted(trees))
    return hashlib.sha256(dump.encode()).hexdigest()


MIGRATIONS = HERE.parent / "src" / "main" / "resources" / "db" / "migration"


def apply_migrations(conn):
    """테스트용 빈 DB에 마이그레이션 SQL을 버전 순서대로 실행한다.

    실제 DB의 스키마는 앱의 Flyway가 관리한다 (루트 README). 여기서는 같은 파일을 그대로 쓴다.
    """
    files = sorted(MIGRATIONS.glob("V*__*.sql"), key=lambda f: int(f.name[1:].split("__")[0]))
    with conn.cursor() as cur:
        for f in files:
            sql = re.sub(r"--[^\n]*", "", f.read_text(encoding="utf-8"))
            for statement in filter(str.strip, sql.split(";")):
                cur.execute(statement)
    conn.commit()


def require_tables(conn, *tables):
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = DATABASE()")
        missing = set(tables) - {row[0] for row in cur.fetchall()}
    if missing:
        raise SystemExit(f"테이블이 없습니다: {sorted(missing)}. 먼저 앱을 실행해 Flyway 마이그레이션을 적용하세요 (루트 README).")
