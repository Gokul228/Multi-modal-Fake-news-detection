"""Create MySQL database and core user table if missing (fixes error 1049 Unknown database)."""
import mysql.connector

import config

REGTB_SQL = """
CREATE TABLE IF NOT EXISTS regtb (
  uid BIGINT NOT NULL AUTO_INCREMENT,
  Name VARCHAR(250) NOT NULL,
  Age VARCHAR(250) NOT NULL,
  Gender VARCHAR(250) NOT NULL,
  Mobile VARCHAR(250) NOT NULL,
  Email VARCHAR(250) NOT NULL,
  Address VARCHAR(250) NOT NULL,
  Profile VARCHAR(250) NOT NULL,
  UserName VARCHAR(250) NOT NULL,
  Password VARCHAR(250) NOT NULL,
  PRIMARY KEY (uid)
) ENGINE=InnoDB DEFAULT CHARSET=utf8
"""


def _validate_db_name(name: str) -> str:
    n = (name or "").strip()
    if not n or not all(ch.isalnum() or ch == "_" for ch in n):
        raise ValueError(
            "MYSQL_DATABASE must be a simple name (letters, digits, underscore), e.g. 25fakenews"
        )
    return n.replace("`", "")


def ensure_mysql_ready() -> None:
    db = _validate_db_name(config.MYSQL_DATABASE)
    kw = dict(
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        host=config.MYSQL_HOST,
        charset=config.MYSQL_CHARSET,
        use_unicode=True,
    )
    conn = None
    try:
        conn = mysql.connector.connect(database=config.MYSQL_DATABASE, **kw)
    except mysql.connector.Error as err:
        if getattr(err, "errno", None) != 1049:
            raise
        base = mysql.connector.connect(**kw)
        cur = base.cursor()
        cur.execute(
            "CREATE DATABASE IF NOT EXISTS `%s` DEFAULT CHARACTER SET utf8 COLLATE utf8_general_ci"
            % (db,)
        )
        cur.close()
        base.close()
        conn = mysql.connector.connect(database=config.MYSQL_DATABASE, **kw)

    cur = conn.cursor()
    cur.execute("SHOW TABLES LIKE %s", ("regtb",))
    if cur.fetchone() is None:
        cur.execute(REGTB_SQL)
        conn.commit()
    cur.close()
    conn.close()
