-- Optional. No-ops when TimescaleDB is not installed, and does not fail the
-- migration if create_hypertable rejects an index (plain Postgres still works).
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb') THEN
        BEGIN
            CREATE EXTENSION IF NOT EXISTS timescaledb;
            PERFORM create_hypertable(
                'observations', 'obs_time', if_not_exists => TRUE, migrate_data => TRUE
            );
            PERFORM create_hypertable(
                'forecasts', 'target_time', if_not_exists => TRUE, migrate_data => TRUE
            );
        EXCEPTION
            WHEN OTHERS THEN
                RAISE NOTICE 'timescaledb hypertable skipped: %', SQLERRM;
        END;
    END IF;
END $$;
