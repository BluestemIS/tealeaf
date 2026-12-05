"""The target's API key: from env, from a named env var (--api-key-env), or typed into the dashboard."""
import argparse
import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient

from tealeaf.cli import _apply_overrides
from tealeaf.config import load_config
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
