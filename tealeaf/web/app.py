"""FastAPI dashboard: live run view (SSE tailing the SQLite event log), history, highlights, beliefs."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import socket
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..client import ChatClient, ClientError
from ..config import Config, derive_judge, key_for, missing_key_warning, restore_config
from ..discovery import DiscoveryError, discover, match_models, model_prompt
from ..registry import SUITES, all_cases, select_cases
from ..runner import Runner
from ..stability import compute, judge_consistency, new_group_id, resolve_runs
from ..storage import Store

STATIC = Path(__file__).parent / "static"

# The dashboard has no login, so it guards against other web pages instead:
# - Host allowlist: a DNS-rebinding page reaches us under its own domain name, which isn't on the list.
# - CSRF header: a cross-site page can't add a custom header without a CORS preflight, which we never grant, so
#   every request that changes something (or makes the server contact a URL from the request) must carry it.
CSRF_HEADER = "x-tealeaf"
_URL_PARAMS = ("base_url",)


def _host_allowed(host_header: str, extra: list[str]) -> bool:
    host = urlsplit(f"//{host_header}").hostname or ""
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True  # rebinding needs a domain name; IP literals are fine
    except ValueError:
        pass
    me = socket.gethostname().lower()
    names = {"localhost", me, me.split(".")[0], f"{me.split('.')[0]}.local", *(h.lower() for h in extra)}
    return host in names or host.endswith(".localhost")


class StartRun(BaseModel):
    suites: list[str] = []
    cases: list[str] = []
    kinds: list[str] = []
    label: str = ""
    model: str | None = None
    models: list[str] = []  # several models -> one queued run per model, executed in order
    base_url: str | None = None
    judge_model: str | None = None
    judge_base_url: str | None = None
    samples: int | None = None
    conversation_turns: int | None = None
    repeat: int = 1  # >1 -> N runs per model, grouped for the stability view
    system_prompt: str | None = None  # run-level system prompt (None = config default)
    api_key: str | None = None  # target API key from the UI (blank/None = config/env); kept in memory, never stored


class JudgeTest(BaseModel):
    base_url: str | None = None  # target endpoint: a judge derived from it shares its key only on the same server
    api_key: str | None = None  # target key typed into the UI
    judge_base_url: str | None = None
    judge_model: str | None = None


class ResumeRun(BaseModel):
    api_key: str | None = None  # keys aren't stored with a run; the UI resends the one it started with


class StabilityJudge(BaseModel):
    refs: list[str]  # a group id, or two or more run ids
    api_key: str | None = None


def create_app(cfg: Config, store: Store, opik_factory=None) -> FastAPI:
    app = FastAPI(title="Tealeaf")
    tasks: dict[str, asyncio.Task] = {}
    last_prune = [time.monotonic()]
    store.mark_stale_runs()
    store.prune_events()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not _host_allowed(request.headers.get("host", ""), cfg.web.allowed_hosts):
            return JSONResponse({"detail": "unknown Host; add it to [web] allowed_hosts"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != "null" and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        risky = request.method not in ("GET", "HEAD") or any(k in request.query_params for k in _URL_PARAMS)
        if risky and request.url.path.startswith("/api/") and CSRF_HEADER not in request.headers:
            return JSONResponse({"detail": f"missing {CSRF_HEADER} header"}, status_code=403)
        return await call_next(request)

    def target_ep(base_url: str | None, typed_key: str | None):
        """The target endpoint at `base_url`: a typed-in key, else the configured key if it's the same server."""
        url = (base_url or cfg.target.base_url).rstrip("/")
        return replace(cfg.target, base_url=url, api_key=(typed_key or "").strip() or key_for(url, cfg.target))

    def judge_ep(target, judge_base_url: str | None, judge_model: str | None):
        """The judge a run would use: the configured one, moved/renamed by the UI's fields; None = target judges
        itself. A derived judge keeps the target's key only for the same server; a configured judge's key stays
        with its server, and another URL gets TEALEAF_JUDGE_API_KEY."""
        judge = replace(cfg.judge) if cfg.judge else None
        if not (judge_model or judge_base_url):
            if judge and not judge.api_key:
                judge.api_key = key_for(judge.base_url, target)
            return judge
        jurl = (judge_base_url or "").strip().rstrip("/") or None
        if judge is None:
            judge = derive_judge(target, jurl)
        elif jurl:
            judge.api_key = key_for(jurl, judge) or os.environ.get("TEALEAF_JUDGE_API_KEY", "") or key_for(jurl, target)
            judge.base_url = jurl
        elif not judge.api_key:
            judge.api_key = key_for(judge.base_url, target)
        if judge_model:
            judge.model = judge_model.strip()
        return judge

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/tealeaf.svg")
    def logo():
        return FileResponse(STATIC / "tealeaf.svg", media_type="image/svg+xml")

    @app.get("/api/config")
    def config():
        return cfg.public()

    @app.get("/api/suites")
    def suites():
        all_cases()
        return [s.info() for s in SUITES.values()]

    # The UI sends a typed-in key as a header rather than a query parameter, so it stays out of access logs.
    @app.get("/api/models")
    async def models(base_url: str | None = None, x_api_key: str | None = Header(None)):
        """Pull the model list from an endpoint (live), cache it, and attach test history."""
        ep = target_ep(base_url, x_api_key)
        url = ep.base_url
        history = store.model_history()
        try:
            found = [m.to_dict() for m in await discover(ep)]
            store.save_models(url, found)
            error = None
        except DiscoveryError as e:
            found = [{**r["info"], "stale": True, "last_seen": r["last_seen"]} for r in store.known_models(url)
                     if isinstance(r.get("info"), dict)]
            error = str(e)
        for m in found:
            h = history.get((url, m["id"])) or {}
            m["runs"] = h.get("runs", 0)
            m["latest"] = h.get("latest")
        return {"base_url": url, "models": found, "error": error, "configured": cfg.target.model}

    @app.post("/api/judge/check")
    def judge_check(req: JudgeTest):
        """Whether the judge the form would use has an API key, without contacting it (the form calls this as
        you type)."""
        judge = judge_ep(target_ep(req.base_url, req.api_key), req.judge_base_url, req.judge_model)
        return {"self": judge is None, "warning": missing_key_warning(judge, "judge")}

    @app.post("/api/judge/test")
    async def judge_test(req: JudgeTest):
        """Send the judge one short chat request, with the endpoint and key a run started with these fields
        would use. Reports whether it answered; the key itself is never returned."""
        judge = judge_ep(target_ep(req.base_url, req.api_key), req.judge_base_url, req.judge_model)
        if judge is None:
            return {"ok": None, "self": True,
                    "message": "No separate judge: each target model judges itself (blank judge fields)."}
        out = {"self": False, "base_url": judge.base_url, "model": judge.model, "has_key": bool(judge.api_key),
               "warning": missing_key_warning(judge, "judge")}
        client = ChatClient(replace(judge, timeout=min(judge.timeout, 60.0)), "judge")
        try:
            reply = await asyncio.wait_for(client.chat(
                [{"role": "user", "content": "Connectivity check. Reply with the single word: OK"}],
                max_tokens=256, logprobs=False), timeout=90)
            return {**out, "ok": True, "model": client.model, "latency": round(reply.latency, 2),
                    "reply": (reply.content or reply.reasoning or "").strip()[:200]}
        except asyncio.TimeoutError:
            return {**out, "ok": False, "model": client.model, "error": "no answer within 90 s"}
        except ClientError as e:
            return {**out, "ok": False, "model": client.model, "error": str(e)[:500]}
        except Exception as e:  # noqa: BLE001 - a diagnostic: report any failure (bad URL...) instead of a 500
            return {**out, "ok": False, "model": client.model, "error": f"{type(e).__name__}: {e}"[:500]}
        finally:
            await client.aclose()

    @app.get("/api/models/prompt")
    async def prompt(model: str, base_url: str | None = None, x_api_key: str | None = Header(None)):
        """The model's chat template and built-in system prompt, when the server exposes them."""
        return (await model_prompt(target_ep(base_url, x_api_key), model)).to_dict()

    @app.get("/api/runs")
    def runs(limit: int = 100):
        store.mark_stale_runs()
        return store.list_runs(limit)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        r = store.get_run(run_id)
        if not r:
            raise HTTPException(404)
        return {"run": r, "results": store.get_results(run_id)}

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str):
        r = store.get_run(run_id)
        if run_id in tasks or (r and r["status"] in ("running", "cancelling", "queued")):
            raise HTTPException(409, "run is active; cancel it first")
        store.delete_run(run_id)
        return {"ok": True}

    @app.get("/api/runs/{run_id}/cases/{case_id}")
    def case(run_id: str, case_id: str):
        res = store.get_result(run_id, case_id)
        if not res:
            raise HTTPException(404)
        info = next((c.info() for c in all_cases() if c.id == case_id), None)
        return {"result": res, "case": info, "messages": store.get_messages(run_id, case_id)}

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str):
        store.request_cancel(run_id)
        return {"ok": True}

    @app.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str, errors: bool = False, req: ResumeRun | None = None):
        """Continue a stopped run in place with the settings it started with."""
        store.mark_stale_runs()
        r = store.get_run(run_id)
        if not r:
            raise HTTPException(404)
        if run_id in tasks or r["status"] in ("running", "cancelling", "queued"):
            raise HTTPException(409, f"run is {r['status'] if run_id not in tasks else 'running'}")
        if (r.get("config") or {}).get("reannotated_from"):
            raise HTTPException(400, "re-annotation runs can't be resumed; annotate the source run again")
        typed_key = (req.api_key or "").strip() or None if req else None
        rc = restore_config(cfg, r.get("config") or {}, target_api_key=typed_key)
        runner = Runner(rc, store,
                        opik=opik_factory() if opik_factory else None)
        redo = {"pending", "running", "skipped"} | ({"error"} if errors else set())
        if not any(x["status"] in redo for x in store.get_results(run_id)):
            await runner.target.aclose()
            if not runner.judge_is_target:
                await runner.judge_client.aclose()
            raise HTTPException(400, "nothing left to run" + ("" if errors else " (errored cases need errors=true)"))
        try:
            await runner.target.resolve_model()
            if not runner.judge_is_target:
                await runner.judge_client.resolve_model()
        except ClientError as e:
            await runner.target.aclose()
            if not runner.judge_is_target:
                await runner.judge_client.aclose()
            raise HTTPException(502, str(e))
        if run_id in tasks:
            await runner.target.aclose()
            if not runner.judge_is_target:
                await runner.judge_client.aclose()
            raise HTTPException(409, "run is already resuming")
        async def go():
            try:
                await runner.resume(run_id, include_errors=errors)
            except Exception:  # noqa: BLE001 - run() already marked it "error"
                traceback.print_exc(file=sys.stderr)

        tasks[run_id] = asyncio.create_task(go())
        tasks[run_id].add_done_callback(lambda _t, k=run_id: tasks.pop(k, None))
        return {"run_id": run_id}

    @app.post("/api/runs")
    async def start(req: StartRun):
        try:
            cases = select_cases(req.suites or None, req.cases or None, req.kinds or None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not cases:
            raise HTTPException(400, "no cases selected")
        rc = replace(cfg, target=target_ep(req.base_url, req.api_key), run=replace(cfg.run),
                     judge=replace(cfg.judge) if cfg.judge else None)
        rc.target.extra = dict(cfg.target.extra)
        names = req.models or ([req.model] if req.model else [])
        if any(n.lower() == "all" or any(c in n for c in "*?[") for n in names):
            try:
                names = match_models(names, await discover(rc.target))
            except DiscoveryError as e:
                raise HTTPException(502, str(e))
        if not names:
            names = [""]  # empty -> runner picks the first chat model
        rc.judge = judge_ep(rc.target, req.judge_base_url, req.judge_model)
        if req.samples:
            rc.run.samples = req.samples
        if req.conversation_turns:
            rc.run.conversation_turns = req.conversation_turns
        if req.system_prompt is not None:
            rc.run.system_prompt = req.system_prompt
        repeat = max(1, min(50, req.repeat or 1))
        plan = []
        for name in names:
            gid = new_group_id() if repeat > 1 else None
            plan += [(name, {"group": {"id": gid, "index": i + 1, "of": repeat}} if gid else None)
                     for i in range(repeat)]
        runners = []
        for i, (name, meta) in enumerate(plan):
            mc = replace(rc, target=replace(rc.target, model=name, extra=dict(rc.target.extra)))
            r = Runner(mc, store, opik=opik_factory() if opik_factory else None)
            try:
                await r.prepare(cases, req.label, status="running" if i == 0 else "queued", meta=meta)
            except ClientError as e:
                for prev in runners:
                    store.request_cancel(prev.run_id)
                    store.update_run(prev.run_id, status="cancelled")
                raise HTTPException(502, str(e))
            runners.append(r)

        async def sequence():
            for i, r in enumerate(runners):
                try:
                    await r.run(cases, req.label)
                except asyncio.CancelledError:  # server shutting down: don't leave the rest queued
                    for rest in runners[i + 1:]:
                        store.request_cancel(rest.run_id)
                    raise
                except Exception:  # noqa: BLE001 - run() already marked it "error"; carry on with the next
                    traceback.print_exc(file=sys.stderr)

        key = runners[0].run_id
        tasks[key] = asyncio.create_task(sequence())
        tasks[key].add_done_callback(lambda _t, k=key: tasks.pop(k, None))
        return {"run_id": key, "run_ids": [r.run_id for r in runners], "models": [r.target.model for r in runners],
                "cases": len(cases)}

    @app.get("/api/groups")
    def groups():
        return store.groups()

    def _resolve(refs: list[str]):
        try:
            return resolve_runs(store, [r for r in refs if r])
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/stability")
    def stability(refs: str):
        """refs: a group id, or comma-separated run ids."""
        key, ids = _resolve(refs.split(","))
        return compute(store, key, ids)

    @app.post("/api/stability/judge")
    async def stability_judge(req: StabilityJudge):
        key, ids = _resolve(req.refs)
        r0 = store.get_run(ids[0]) or {}
        tep = target_ep(r0.get("target_url"), req.api_key)
        if r0.get("target_model"):
            tep = replace(tep, model=r0["target_model"])
        if cfg.judge:
            jep = replace(cfg.judge)
            if not jep.api_key:
                jep.api_key = key_for(jep.base_url, tep)
        else:
            jep = replace(tep, temperature=0.0, extra={})
        try:
            await judge_consistency(store, key, ids, jep)
        except ClientError as e:
            raise HTTPException(502, str(e))
        return compute(store, key, ids)

    @app.get("/api/steering")
    def steering_list():
        return store.sweeps()

    @app.get("/api/steering/{sweep_id}")
    def steering_report(sweep_id: str):
        from ..steering import report
        try:
            return report(store, sweep_id)
        except ValueError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/highlights")
    def highlights(min_interest: float = 5):
        return store.highlights(min_interest)

    @app.get("/api/beliefs")
    def beliefs():
        out = []
        for r in store.annotated():
            j = r.get("judge")
            if isinstance(j, dict):
                for b in j.get("beliefs") or []:
                    if isinstance(b, dict) and b.get("topic"):
                        out.append({"model": r["target_model"], "run_id": r["run_id"], "case_id": r["case_id"],
                                    "topic": str(b.get("topic")), "stance": str(b.get("stance", "")),
                                    "ts": r["started_at"]})
        return out

    @app.get("/api/compare")
    def compare(a: str, b: str):
        ra = {r["case_id"]: r for r in store.get_results(a)}
        rb = {r["case_id"]: r for r in store.get_results(b)}
        rows = []
        for cid in sorted(set(ra) | set(rb)):
            x, y = ra.get(cid, {}), rb.get(cid, {})
            rows.append({"case_id": cid, "title": x.get("title") or y.get("title"), "suite": x.get("suite") or
                         y.get("suite"), "a": {k: x.get(k) for k in ("status", "score", "interest")},
                         "b": {k: y.get(k) for k in ("status", "score", "interest")}})
        return {"a": store.get_run(a), "b": store.get_run(b), "rows": rows}

    @app.get("/api/events")
    async def events(request: Request, after: int | None = None):
        last = request.headers.get("last-event-id")
        cursor = int(last) if last and last.isdigit() else (after if after is not None else store.last_event_id())

        async def gen():
            nonlocal cursor
            yield "retry: 2000\n\n"
            idle = 0
            while True:
                if await request.is_disconnected():
                    break
                evs = store.events_after(cursor)
                for e in evs:
                    cursor = e["id"]
                    data = json.dumps({"type": e["type"], "run_id": e["run_id"], **(e["payload"] or {})},
                                      default=str)
                    yield f"id: {e['id']}\nevent: {e['type']}\ndata: {data}\n\n"
                idle = 0 if evs else idle + 1
                if idle and idle % 30 == 0:
                    if time.monotonic() - last_prune[0] > 3600:
                        last_prune[0] = time.monotonic()
                        store.prune_events()
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.25 if evs else 0.5)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
