#!/bin/sh
# Creates the database and owner role of MLflow (the tracking store; the basic-auth tables of
# MLflow live in the same database). Runs once, on the first start of an empty data volume
# (docker-entrypoint-initdb.d).
#
# Name and password never enter the SQL text or a command line: psql reads them from the
# environment (\getenv) and quotes them itself (:"var" identifier, :'var' literal), so every
# character is allowed.
set -eu

echo "init-databases: creating role and database for MLflow"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<'SQL'
\getenv db_user MLFLOW_DB_USER
\getenv db_password MLFLOW_DB_PASSWORD
\getenv db_name MLFLOW_DB_NAME
CREATE ROLE :"db_user" LOGIN PASSWORD :'db_password';
CREATE DATABASE :"db_name" OWNER :"db_user";
REVOKE ALL ON DATABASE :"db_name" FROM PUBLIC;
SQL
