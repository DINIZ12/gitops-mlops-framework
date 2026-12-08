# Footprint `idle-core-airflow-serving` (2026-12-08T08:08:36+00:00)

Duration 180.0 s, interval 5.0 s, 37 of 37 sample rounds succeeded, 37 with data. CPU in % of one core. Limit "none": no memory limit (the host total); it is not in the limit sum.

| container | service | samples | mem mean MiB | mem peak MiB | limit MiB | CPU mean % | CPU peak % |
|---|---|---:|---:|---:|---:|---:|---:|
| mlops-airflow-apiserver-1 | airflow-apiserver | 37 | 256.1 | 256.1 | 1024.0 | 0.12 | 0.15 |
| mlops-airflow-dag-processor-1 | airflow-dag-processor | 37 | 224.5 | 299.4 | 512.0 | 4.6 | 90.07 |
| mlops-airflow-scheduler-1 | airflow-scheduler | 37 | 315.0 | 315.3 | 1536.0 | 1.87 | 3.21 |
| mlops-airflow-triggerer-1 | airflow-triggerer | 37 | 310.7 | 414.2 | 512.0 | 5.02 | 51.29 |
| mlops-mlflow-1 | mlflow | 37 | 422.9 | 422.9 | 1024.0 | 0.52 | 7.28 |
| mlops-model-api-1 | model-api | 37 | 172.3 | 172.3 | 1024.0 | 0.87 | 7.32 |
| mlops-postgres-1 | postgres | 37 | 72.1 | 73.9 | 768.0 | 1.43 | 2.86 |
| mlops-seaweedfs-1 | seaweedfs | 37 | 180.1 | 195.0 | 768.0 | 0.31 | 0.46 |
| **total** | | 37 | 1953.6 | 2061.3 | 7168.0 | 14.74 | 101.33 |
