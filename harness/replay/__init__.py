"""Replay driver of the closed loop (brief 3.9; report Section 5.1; D15, D18, D32).

``python -m harness replay run`` replays TLC months day by day against the running cluster:
live requests to the model API, a ``monitoring`` run per day, the month's file published to
the bucket ``tlc-mirror`` and an ``ingestion`` run at month end, and a wait for every run
these trigger. ``python -m harness replay dag-run`` starts one DAG run with the same client.

It uses only public interfaces: the model API, the Airflow REST API, the object store and the
harness's own scenario functions. Every HTTP client takes an injectable transport, so the
whole driver runs offline against fakes (``tests/harness/test_replay_*.py``).
"""

from __future__ import annotations
