FROM apache/airflow:2.10.5-python3.12

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/guardian-layer \
    && chown airflow:root /opt/guardian-layer

USER airflow
RUN git config --global --add safe.directory /opt/guardian-layer \
    && pip install --no-cache-dir \
    apache-airflow-providers-docker \
    httpx \
    tenacity \
    --constraint \
    https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt
