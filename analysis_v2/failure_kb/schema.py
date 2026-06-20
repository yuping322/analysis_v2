TABLE_NAME = "factor_failures"

FAILURE_KB_SCHEMA = """
CREATE TABLE IF NOT EXISTS factor_failures (
    id INTEGER PRIMARY KEY,
    factor_name TEXT NOT NULL,
    expression TEXT,
    universe TEXT,
    failure_reason TEXT NOT NULL,
    failure_detail TEXT,
    ic_mean REAL,
    ic_ir REAL,
    oos_sharpe REAL,
    failing_gates TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    tags TEXT
);

CREATE INDEX IF NOT EXISTS idx_factor_name ON factor_failures(factor_name);
CREATE INDEX IF NOT EXISTS idx_universe ON factor_failures(universe);
CREATE INDEX IF NOT EXISTS idx_failure_reason ON factor_failures(failure_reason);
CREATE INDEX IF NOT EXISTS idx_expression ON factor_failures(expression);
CREATE INDEX IF NOT EXISTS idx_created_at ON factor_failures(created_at);
"""

FAILURE_SUMMARY_VIEW = """
CREATE VIEW IF NOT EXISTS failure_summary AS
SELECT
    failure_reason,
    COUNT(*) AS count,
    ROUND(AVG(ic_mean), 4) AS avg_ic_mean,
    ROUND(AVG(ic_ir), 4) AS avg_ic_ir,
    ROUND(AVG(oos_sharpe), 4) AS avg_oos_sharpe
FROM factor_failures
GROUP BY failure_reason
ORDER BY count DESC;
"""
