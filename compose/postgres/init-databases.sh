#!/bin/sh
# Creates one database + owner role per platform component (MLflow, Airflow).
# Runs once, on the first start of an empty data volume (docker-entrypoint-initdb.d).
set -eu

create_db() {
  db_user="$1"
  db_password="$2"
  db_name="$3"
  echo "init-databases: creating role '${db_user}' and database '${db_name}'"
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
    -v db_user="$db_user" -v db_password="$db_password" -v db_name="$db_name" <<'SQL'
CREATE ROLE :"db_user" LOGIN PASSWORD :'db_password';
CREATE DATABASE :"db_name" OWNER :"db_user";
REVOKE ALL ON DATABASE :"db_name" FROM PUBLIC;
SQL
}

create_db "$MLFLOW_DB_USER" "$MLFLOW_DB_PASSWORD" "$MLFLOW_DB_NAME"
create_db "$AIRFLOW_DB_USER" "$AIRFLOW_DB_PASSWORD" "$AIRFLOW_DB_NAME"
