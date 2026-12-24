# CI evidence: the container built, started and proved

Workflow run: https://github.com/kareemtalaaat/risklens-deployed/actions/runs/51619669998
Commit: 3a28250. Runner: GitHub Actions ubuntu-latest, Docker on the runner.

The log below shows the suite running inside the built image (29 passed), the
runtime image starting, `/health` answering 200, `whoami` and `id` inside the
running container (appuser, uid 10001, not root), a real `/predict` response, a 422
for a wrong-typed request, and the container logs.

```
============================= test session starts ==============================
=============================== warnings summary ===============================
======================== 29 passed, 2 warnings in 1.78s ========================
#15 [runtime 2/2] RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
== /health ==
HTTP/1.1 200 OK
== whoami inside the running container ==
appuser
uid=10001(appuser) gid=10001(appuser) groups=10001(appuser)
== /predict with a valid body ==
HTTP/1.1 200 OK
{"probability":0.084067,"decision":"contact","threshold_used":0.05}
== /predict with a wrong type, expect 422 ==
HTTP/1.1 422 Unprocessable Entity
{"detail":[{"type":"int_parsing","loc":["body","age"],"msg":"Input should be a valid integer, unable to parse string as an integer","input":"forty one"}]}
== 422 schema published for POST /predict ==
== container logs ==
```

The run page is `screenshots/ci_run.png`, the full job log is `ci_job_log.txt` (GitHub
shows logs only to a signed-in account, so it is committed as text), and the same log
is attached to the run as the `risklens-ci-log` artifact.
