#!/bin/sh
# Creates the MLflow database and its owner role. Runs once, on the first start of an empty
# data volume (docker-entrypoint-initdb.d). Same statements as compose/postgres. The Airflow
# database is created by the Job airflow-db-init (airflow-db-init.yaml), which also works on a
# running cluster whose data volume is not empty.
set -eu

echo "init-databases: creating role '${MLFLOW_DB_USER}' and database '${MLFLOW_DB_NAME}'"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  -v db_user="$MLFLOW_DB_USER" -v db_password="$MLFLOW_DB_PASSWORD" -v db_name="$MLFLOW_DB_NAME" <<'SQL'
CREATE ROLE :"db_user" LOGIN PASSWORD :'db_password';
CREATE DATABASE :"db_name" OWNER :"db_user";
REVOKE ALL ON DATABASE :"db_name" FROM PUBLIC;
SQL
