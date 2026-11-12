# Footprint `manual-train-2023-12` (2026-11-12T17:37:33+00:00)

Duration 300.0 s, interval 5.0 s, 61 sample rounds. CPU in % of one core.

| container | service | samples | mem mean MiB | mem peak MiB | limit MiB | CPU mean % | CPU peak % |
|---|---|---:|---:|---:|---:|---:|---:|
| mlops-airflow-apiserver-1 | airflow-apiserver | 61 | 301.9 | 302.1 | 1024.0 | 0.57 | 5.85 |
| mlops-airflow-dag-processor-1 | airflow-dag-processor | 61 | 236.4 | 313.8 | 512.0 | 8.25 | 99.62 |
| mlops-airflow-scheduler-1 | airflow-scheduler | 61 | 376.1 | 383.9 | 1536.0 | 4.23 | 13.15 |
| mlops-airflow-triggerer-1 | airflow-triggerer | 61 | 306.9 | 410.7 | 512.0 | 10.34 | 51.77 |
| mlops-mlflow-1 | mlflow | 61 | 394.3 | 401.4 | 1024.0 | 2.61 | 21.49 |
| mlops-postgres-1 | postgres | 61 | 60.0 | 61.7 | 768.0 | 3.92 | 12.84 |
| mlops-seaweedfs-1 | seaweedfs | 61 | 179.4 | 187.3 | 768.0 | 1.35 | 17.63 |
| mlops-trainer-run-88db45b7a984 | trainer | 60 | 601.6 | 641.9 | 1536.0 | 391.76 | 409.0 |
| **total** | | 61 | 2446.8 | 2592.8 | 7680.0 | 416.61 | 509.79 |
