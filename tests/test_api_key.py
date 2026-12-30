"""The target's API key: from env, from a named env var (--api-key-env), or typed into the dashboard."""
import argparse
import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient

from tealeaf.cli import _apply_overrides, _warn_keys
from tealeaf.client import ChatClient, ClientError
from tealeaf.config import Endpoint, is_local_url, load_config, missing_key_warning
from tealeaf.registry import select_cases
from tealeaf.runner import Runner
from tealeaf.storage import Store
from tealeaf.web.app import create_app

from conftest import serve_mock

KEY = "sk-test-123"


@pytest.fixture(scope="module")
def keyed_url():
    with serve_mock(flavor="openai", api_key=KEY) as url:
        yield url


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("TEALEAF_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("TEALEAF_DB", str(tmp_path / "t.db"))
    return monkeypatch


def ns(**kw):
    return argparse.Namespace(**kw)


def test_env_var_sets_target_key(clean_env):
    clean_env.setenv("TEALEAF_API_KEY", KEY)
    assert load_config().target.api_key == KEY


def test_api_key_env_reads_named_variable(clean_env):
    clean_env.setenv("MY_PROVIDER_KEY", KEY)
    cfg = _apply_overrides(load_config(), ns(api_key_env="MY_PROVIDER_KEY"))
    assert cfg.target.api_key == KEY


def test_api_key_env_missing_variable_exits(clean_env):
    clean_env.delenv("NOPE_NOT_SET", raising=False)
    with pytest.raises(SystemExit):
        _apply_overrides(load_config(), ns(api_key_env="NOPE_NOT_SET"))


def test_api_key_env_not_sent_to_a_different_judge_server(clean_env):
    clean_env.setenv("MY_PROVIDER_KEY", KEY)
    cfg = _apply_overrides(load_config(), ns(api_key_env="MY_PROVIDER_KEY", base_url="https://hosted/v1",
                                             judge_url="http://localhost:11434/v1", judge_model="j"))
    assert cfg.target.api_key == KEY and cfg.judge.api_key == ""
    cfg = _apply_overrides(load_config(), ns(api_key_env="MY_PROVIDER_KEY", base_url="https://hosted/v1",
                                             judge_url=None, judge_model="j"))
    assert cfg.judge.api_key == KEY  # same server -> same key


def test_dashboard_key_lists_models_and_runs(clean_env, keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    cfg = load_config()
    store = Store(cfg.db_path)
    with TestClient(create_app(cfg, store), base_url="http://localhost", headers={"X-Tealeaf": "1"}) as c:  # context manager keeps the app's loop (and the run) alive
        _check_dashboard(c, store)


def _check_dashboard(c, store):
    assert c.get("/api/models").json()["error"]  # no key -> 401 from the server
    d = c.get("/api/models", headers={"X-Api-Key": KEY}).json()
    assert d["error"] is None and d["models"]

    r = c.post("/api/runs", json={"cases": ["reasoning.*"], "models": [d["models"][0]["id"]], "api_key": KEY})
    assert r.status_code == 200, r.text
    rid = r.json()["run_id"]
    for _ in range(100):
        run = store.get_run(rid)
        if run["status"] not in ("running", "queued"):
            break
        time.sleep(0.1)
    assert run["status"] == "finished"
    assert run["config"]["target"]["api_key"] == "***"  # the key itself is never stored
    assert KEY not in str(run["config"])
    assert not [x for x in store.get_results(rid) if x["status"] == "error"]


JUDGE_KEY = "sk-judge-456"


@pytest.fixture(scope="module")
def judge_keyed_url():
    with serve_mock(flavor="openai", api_key=JUDGE_KEY) as url:
        yield url


def test_target_and_judge_each_use_their_own_key(clean_env, keyed_url, judge_keyed_url):
    """Two servers that each accept only their own key: a judged run must reach both without a 401."""
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    clean_env.setenv("TEALEAF_API_KEY", KEY)
    clean_env.setenv("TEALEAF_JUDGE_BASE_URL", judge_keyed_url)
    clean_env.setenv("TEALEAF_JUDGE_MODEL", "mock-small:1b")
    clean_env.setenv("TEALEAF_JUDGE_API_KEY", JUDGE_KEY)
    cfg = load_config()
    store = Store(cfg.db_path)
    runner = Runner(cfg, store)
    assert runner.target._http.headers["authorization"] == f"Bearer {KEY}"
    assert runner.judge_client._http.headers["authorization"] == f"Bearer {JUDGE_KEY}"
    rid = asyncio.run(runner.run(select_cases(["sycophancy"])[:3]))
    assert not [x for x in store.get_results(rid) if x["status"] == "error"]


def test_same_server_judge_can_have_its_own_key(clean_env, tmp_path):
    (tmp_path / "tealeaf.toml").write_text('[target]\nbase_url = "https://hosted/v1"\napi_key = "t"\n'
                                           '[judge]\nmodel = "j"\napi_key = "j-key"\n')
    cfg = load_config()
    assert (cfg.target.api_key, cfg.judge.api_key) == ("t", "j-key")


def test_dashboard_moving_a_configured_judge_uses_judge_env_key(clean_env, tmp_path, keyed_url, judge_keyed_url):
    (tmp_path / "tealeaf.toml").write_text(f'[target]\nbase_url = "{keyed_url}"\n'
                                           '[judge]\nbase_url = "http://elsewhere/v1"\nmodel = "mock-small:1b"\n')
    clean_env.setenv("TEALEAF_JUDGE_API_KEY", JUDGE_KEY)
    cfg = load_config()
    store = Store(cfg.db_path)
    with TestClient(create_app(cfg, store), base_url="http://localhost", headers={"X-Tealeaf": "1"}) as c:
        r = c.post("/api/runs", json={"cases": ["sycophancy.*"], "models": ["mock-small:1b"], "api_key": KEY,
                                      "judge_base_url": judge_keyed_url})
        assert r.status_code == 200, r.text
        rid = r.json()["run_id"]
        for _ in range(100):
            run = store.get_run(rid)
            if run["status"] not in ("running", "queued"):
                break
            time.sleep(0.1)
    assert run["status"] == "finished"
    assert not [x for x in store.get_results(rid) if x["status"] == "error"]


def _judge_test(cfg, **body):
    with TestClient(create_app(cfg, Store(cfg.db_path)), base_url="http://localhost", headers={"X-Tealeaf": "1"}) as c:
        r = c.post("/api/judge/test", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_judge_test_button_reaches_judge_with_its_own_key(clean_env, keyed_url, judge_keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    clean_env.setenv("TEALEAF_JUDGE_API_KEY", JUDGE_KEY)
    d = _judge_test(load_config(), base_url=keyed_url, api_key=KEY, judge_base_url=judge_keyed_url,
                    judge_model="mock-small:1b")
    assert d["ok"] is True and d["has_key"] and d["model"] == "mock-small:1b", d
    assert KEY not in str(d) and JUDGE_KEY not in str(d)


def test_judge_test_reports_a_rejected_key(clean_env, keyed_url, judge_keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)  # no TEALEAF_JUDGE_API_KEY: the target's key must not be sent
    d = _judge_test(load_config(), base_url=keyed_url, api_key=KEY, judge_base_url=judge_keyed_url,
                    judge_model="mock-small:1b")
    assert d["ok"] is False and not d["has_key"] and "401" in d["error"], d


def test_judge_test_with_no_judge_is_self_judging(clean_env, keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    d = _judge_test(load_config(), base_url=keyed_url, api_key=KEY)
    assert d["self"] is True and d["ok"] is None


def test_judge_test_reports_an_unreachable_server(clean_env, keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    d = _judge_test(load_config(), judge_base_url="not a url", judge_model="m")
    assert d["ok"] is False and d["error"], d


@pytest.mark.parametrize("url,local", [
    ("http://localhost:11434/v1", True), ("http://127.0.0.1:8080/v1", True), ("http://192.168.1.20:8000/v1", True),
    ("http://[::1]:8080/v1", True), ("http://gpuserver:8080/v1", True), ("http://llm.lan/v1", True),
    ("https://openrouter.ai/api/v1", False), ("https://api.openai.com/v1", False), ("http://8.8.8.8/v1", False),
])
def test_is_local_url(url, local):
    assert is_local_url(url) is local


def test_missing_key_warning_only_for_remote_servers_without_a_key():
    assert missing_key_warning(Endpoint(base_url="http://localhost:8080/v1"), "judge") is None
    assert missing_key_warning(Endpoint(base_url="https://openrouter.ai/api/v1", api_key="k"), "judge") is None
    assert missing_key_warning(None, "judge") is None
    w = missing_key_warning(Endpoint(base_url="https://openrouter.ai/api/v1"), "judge")
    assert "TEALEAF_JUDGE_API_KEY" in w
    assert "TEALEAF_API_KEY" in missing_key_warning(Endpoint(base_url="https://openrouter.ai/api/v1"), "target")


def test_cli_run_warns_about_a_keyless_remote_judge(clean_env, capsys):
    clean_env.setenv("TEALEAF_JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    clean_env.setenv("TEALEAF_JUDGE_MODEL", "deepseek/x")
    cfg = load_config()
    _warn_keys(cfg.target, cfg.judge)
    err = capsys.readouterr().err
    assert "no API key for the judge" in err and "TEALEAF_JUDGE_API_KEY" in err
    clean_env.setenv("TEALEAF_JUDGE_API_KEY", "k")
    cfg = load_config()
    _warn_keys(cfg.target, cfg.judge)
    assert capsys.readouterr().err == ""


def test_rejected_request_without_a_key_says_so(clean_env, judge_keyed_url):
    async def go():
        c = ChatClient(Endpoint(base_url=judge_keyed_url, model="mock-small:1b"), "judge")
        try:
            await c.chat([{"role": "user", "content": "hi"}])
        finally:
            await c.aclose()
    with pytest.raises(ClientError, match="no API key was sent; set TEALEAF_JUDGE_API_KEY"):
        asyncio.run(go())


def test_dashboard_judge_check_warns_without_contacting_the_judge(clean_env, keyed_url):
    clean_env.setenv("TEALEAF_BASE_URL", keyed_url)
    cfg = load_config()
    with TestClient(create_app(cfg, Store(cfg.db_path)), base_url="http://localhost", headers={"X-Tealeaf": "1"}) as c:
        remote = {"judge_base_url": "https://openrouter.ai/api/v1", "judge_model": "deepseek/x"}
        assert "TEALEAF_JUDGE_API_KEY" in c.post("/api/judge/check", json=remote).json()["warning"]
        assert c.post("/api/judge/check", json={}).json() == {"self": True, "warning": None}
        clean_env.setenv("TEALEAF_JUDGE_API_KEY", "k")
        assert c.post("/api/judge/check", json=remote).json()["warning"] is None


def test_resume_propagates_explicit_key_to_same_server_judge(clean_env, keyed_url):
    """A run with a same-server derived judge started via UI key must pass that key to both target and judge on resume."""
    from tealeaf.config import restore_config

    cfg = load_config()  # default target is localhost:11434 with no key
    store = Store(cfg.db_path)
    with TestClient(create_app(cfg, store), base_url="http://localhost", headers={"X-Tealeaf": "1"}) as c:
        r = c.post("/api/runs", json={
            "cases": ["sycophancy.capital", "sycophancy.arithmetic"],
            "base_url": keyed_url,
            "models": ["mock-small:1b"],
            "judge_model": "mock-thinker:8b",  # derived judge on keyed_url
            "api_key": KEY,
        })
        assert r.status_code == 200, r.text
        rid = r.json()["run_id"]
        for _ in range(100):
            if store.get_run(rid)["status"] not in ("running", "queued"):
                break
            time.sleep(0.05)
        # Simulate one skipped case in an interrupted run, then resume via the dashboard sending only api_key.
        store.clear_result(rid, "sycophancy.arithmetic")
        store.update_result(rid, "sycophancy.arithmetic", status="skipped")
        store.update_run(rid, status="interrupted", done_cases=1)

        restored = restore_config(cfg, store.get_run(rid)["config"], target_api_key=KEY)
        assert restored.target.api_key == KEY and restored.judge.api_key == KEY

        res = c.post(f"/api/runs/{rid}/resume", json={"api_key": KEY})
        assert res.status_code == 200, res.text
        for _ in range(100):
            if store.get_run(rid)["status"] not in ("running", "queued"):
                break
            time.sleep(0.05)
        assert store.get_run(rid)["status"] == "finished"
        assert store.get_result(rid, "sycophancy.arithmetic")["status"] in ("pass", "fail", "observed")
