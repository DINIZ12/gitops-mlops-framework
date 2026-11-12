# Footprint `idle-core-airflow` (2026-11-12T16:45:39+00:00)

Duration 200.0 s, interval 5.0 s, 41 sample rounds. CPU in % of one core.

| container | service | samples | mem mean MiB | mem peak MiB | limit MiB | CPU mean % | CPU peak % |
|---|---|---:|---:|---:|---:|---:|---:|
| mlops-airflow-apiserver-1 | airflow-apiserver | 41 | 308.3 | 308.4 | 1024.0 | 0.67 | 3.6 |
| mlops-airflow-dag-processor-1 | airflow-dag-processor | 41 | 224.5 | 246.9 | 512.0 | 6.49 | 98.29 |
| mlops-airflow-scheduler-1 | airflow-scheduler | 41 | 350.1 | 398.3 | 1536.0 | 3.87 | 15.76 |
| mlops-airflow-triggerer-1 | airflow-triggerer | 41 | 252.7 | 375.7 | 384.0 | 6.03 | 52.16 |
| mlops-mlflow-1 | mlflow | 41 | 380.6 | 380.6 | 1024.0 | 0.18 | 0.22 |
| mlops-postgres-1 | postgres | 41 | 57.8 | 58.3 | 768.0 | 2.99 | 7.44 |
| mlops-seaweedfs-1 | seaweedfs | 41 | 203.6 | 218.8 | 768.0 | 0.47 | 2.35 |
| **total** | | 41 | 1777.6 | 1880.4 | 6016.0 | 20.69 | 108.1 |
