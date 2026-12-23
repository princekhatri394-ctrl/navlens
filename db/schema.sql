-- NAVLens PostgreSQL 16 schema
-- Idempotent: safe to run more than once.

BEGIN;

-- Users
CREATE TABLE IF NOT EXISTS users (
    id            BIGSERIAL PRIMARY KEY,
    email         VARCHAR(255) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Mutual fund schemes
CREATE TABLE IF NOT EXISTS schemes (
    scheme_code           INTEGER PRIMARY KEY,
    scheme_name           TEXT NOT NULL,
    fund_house            TEXT,
    scheme_type           TEXT,
    scheme_category       TEXT,
    isin_growth           VARCHAR(12),
    isin_div_reinvestment VARCHAR(12),
    updated_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_schemes_category
    ON schemes (scheme_category);

-- Daily NAV history
CREATE TABLE IF NOT EXISTS nav_history (
    scheme_code INTEGER NOT NULL REFERENCES schemes (scheme_code) ON DELETE CASCADE,
    nav_date    DATE NOT NULL,
    nav         NUMERIC(14, 4) NOT NULL CHECK (nav > 0),
    source      VARCHAR(20) NOT NULL DEFAULT 'mfapi',
    ingested_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (scheme_code, nav_date)
);

CREATE INDEX IF NOT EXISTS idx_nav_history_nav_date_desc
    ON nav_history (nav_date DESC);

-- User transactions
CREATE TABLE IF NOT EXISTS transactions (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT REFERENCES users (id) ON DELETE SET NULL,
    scheme_code INTEGER NOT NULL REFERENCES schemes (scheme_code),
    txn_date    DATE NOT NULL,
    txn_type    VARCHAR(10) NOT NULL CHECK (txn_type IN ('BUY', 'SELL')),
    units       NUMERIC(16, 4) NOT NULL CHECK (units > 0),
    nav_at_txn  NUMERIC(14, 4) NOT NULL CHECK (nav_at_txn > 0),
    amount_inr  NUMERIC(16, 2) NOT NULL CHECK (amount_inr > 0),
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_transactions_scheme_date
    ON transactions (scheme_code, txn_date);

COMMIT;
