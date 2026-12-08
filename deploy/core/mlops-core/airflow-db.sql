-- Database "airflow" and its owner role in the cluster's PostgreSQL (brief D2), idempotent:
-- run by the Job "airflow-db-init" (airflow-db-init.yaml) on a fresh cluster and on a running
-- one. The values come from the environment through \getenv and reach the server only as
-- quoted literals and identifiers (format %L / %I), so a password may contain any character.
-- Re-running sets the password of deploy/.env again (ALTER ROLE).
\set ON_ERROR_STOP on
\getenv db_name AIRFLOW_DB_NAME
\getenv db_user AIRFLOW_DB_USER
\getenv db_password AIRFLOW_DB_PASSWORD

SELECT format('CREATE ROLE %I LOGIN', :'db_user')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = :'db_user') \gexec

SELECT format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :'db_user', :'db_password') \gexec

SELECT format('CREATE DATABASE %I OWNER %I', :'db_name', :'db_user')
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = :'db_name') \gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'db_name') \gexec
SELECT format('GRANT ALL ON DATABASE %I TO %I', :'db_name', :'db_user') \gexec

SELECT 'airflow-db-init: role and database ready' AS result;
