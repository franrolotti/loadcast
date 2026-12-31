"""The operational loop end to end: train -> daily forecasts -> dashboard data."""

import json

import pandas as pd
import pytest
import yaml

from loadcast import backtest, dashboard, live
from tests.conftest import synthetic_country


@pytest.fixture(scope="module")
def operated(cfg, tmp_path_factory):
    root = tmp_path_factory.mktemp("ops")
    data = synthetic_country("2021-01-01", "2022-08-31")
    cfg = type(cfg)(**{**cfg.__dict__, "countries": {"ES": cfg.countries["ES"]}})
    patch = pytest.MonkeyPatch()
    patch.setattr(live, "MODELS_DIR", root / "models")
    patch.setattr(live, "HISTORY_DIR", root / "history")
    patch.setattr(live, "LIVE_FILE", root / "live.yaml")
    patch.setattr(dashboard, "HISTORY_DIR", root / "history")
    patch.setattr(live, "load_processed", lambda cfg, code: data[:"2022-06-30"])
    patch.setattr(
        live,
        "_recent_frame",
        lambda cfg, code, target, with_weather=True: data[
            target - pd.Timedelta("21D") : target + pd.Timedelta("23h")
        ],
    )

    # Run "old" forecasts alone for five days, then a second run joins it as a challenger.
    old = live.train(cfg, run="old")
    new = live.train(cfg, run="new")
    models = [m for m in cfg.models if m != "tso"]
    live_file = {"live": [{"run": old, "models": models}]}
    for day in pd.date_range("2022-07-01", "2022-07-10", tz="UTC"):
        if day == pd.Timestamp("2022-07-06", tz="UTC"):
            live_file["live"].append({"run": new, "models": ["xgboost"]})
        (root / "live.yaml").write_text(yaml.safe_dump(live_file))
        live.forecast(cfg, now=day + pd.Timedelta("9h15min"))
    site = dashboard.build(cfg, out=root / "site")
    yield root, models, json.loads((site / "data.json").read_text())
    patch.undo()


def test_one_forecast_file_per_day_with_every_live_model(operated):
    root, models, _ = operated
    files = sorted((root / "history" / "forecasts" / "ES").glob("*.csv"))
    assert [f.stem for f in files][:2] == ["2022-07-02", "2022-07-03"] and len(files) == 10
    first, last = pd.read_csv(files[0]), pd.read_csv(files[-1])
    assert set(first["model"]) == set(models) and set(first["run"]) == {"old"}
    assert len(last) == 24 * (len(models) + 1)
    assert last.loc[last["model"] == "transformer", "q0.5"].notna().all()


def test_rerun_only_adds_new_pairs(operated, cfg):
    root, models, _ = operated
    path = root / "history" / "forecasts" / "ES" / "2022-07-11.csv"
    before = pd.read_csv(path)
    live.forecast(
        type(cfg)(**{**cfg.__dict__, "countries": {"ES": cfg.countries["ES"]}}),
        now=pd.Timestamp("2022-07-10 10:00", tz="UTC"),
    )
    pd.testing.assert_frame_equal(pd.read_csv(path), before)


def test_dashboard_has_every_series_and_card(operated, cfg):
    _, models, data = operated
    es = data["countries"][0]
    keys = {(s["run"], s["model"]) for s in es["series"]}
    assert keys == {("old", m) for m in models} | {("new", "xgboost")}
    new = next(s for s in es["series"] if s["run"] == "new")
    assert len(new["rows"]) == 24 * 5 and len(new["rows"][0]) == 4
    assert es["actual"] and all(len(r) == 3 for r in es["actual"])
    assert {(c["run"], c["country"]) for c in data["cards"]} == {("old", "ES"), ("new", "ES")}
    assert data["cards"][0]["validation"]["xgboost"]["MAPE"] > 0
    test = {row["model"]: row for row in data["cards"][0]["test"]}
    assert set(test) == set(cfg.models) and test["tso"]["DM vs TSO"] is None
    assert test["xgboost"]["MAPE (%)"] > 0 and test["xgboost"]["Coverage 80% (%)"] is not None
    assert data["cards"][0]["test_period"] == ["2022-06-01", "2022-06-30"]
    curves = data["cards"][0]["curves"]
    assert set(curves) == {"xgboost", "lstm", "transformer"}
    for curve in curves.values():
        assert len(curve["train"]) == len(curve["valid"]) > 0 and curve["best"] >= 0
    assert len(data["jobs"]) == 10 and data["jobs"][0]["status"] == {"ES": "ok"}


def test_backtest_fold_is_stored_in_the_run_card(operated, cfg, monkeypatch):
    root, _, _ = operated
    data = synthetic_country("2021-01-01", "2022-08-31")
    monkeypatch.setattr(backtest, "load_processed", lambda cfg, code: data)
    monkeypatch.setattr(backtest, "MODELS_DIR", root / "models")
    es = type(cfg)(**{**cfg.__dict__, "countries": {"ES": cfg.countries["ES"]}})
    pred = backtest._fold(es, "ES", 2022)
    assert set(pred["model"]) == set(cfg.models) and pred["actual"].notna().any()
    backtest._attach(es, "old", "ES", pred)
    card = json.loads((root / "models" / "old" / "ES" / "card.json").read_text())
    assert card["backtest"]["test_years"] == [2022]
    assert {row["model"] for row in card["backtest"]["scores"]} == set(cfg.models)


def test_backfill_uses_only_what_was_known_at_the_issue_time(operated, cfg, monkeypatch, tmp_path):
    data = synthetic_country("2021-01-01", "2022-08-31")
    corrupted = data.copy()
    corrupted.loc["2022-07-19 09:00":, "load"] *= 10  # after the issue time of 2022-07-20
    es = type(cfg)(**{**cfg.__dict__, "countries": {"ES": cfg.countries["ES"]}})
    now = pd.Timestamp("2022-07-21 10:00", tz="UTC")
    path = tmp_path / "forecasts" / "ES" / "2022-07-20.csv"
    preds = []
    for frame in (data, corrupted):
        monkeypatch.setattr(live, "HISTORY_DIR", tmp_path)
        monkeypatch.setattr(
            live,
            "_archived_frame",
            lambda cfg, code, target, f=frame: f[
                target - pd.Timedelta("21D") : target + pd.Timedelta("23h")
            ],
        )
        path.unlink(missing_ok=True)
        live.backfill(es, "2022-07-20", now=now)
        preds.append(pd.read_csv(path))
    pd.testing.assert_frame_equal(*preds)
    assert (preds[0]["issued_at"] == now.isoformat(timespec="seconds")).all()
    live.backfill(es, "2022-07-20", now=now + pd.Timedelta("1h"))  # nothing left to add
    pd.testing.assert_frame_equal(pd.read_csv(path), preds[1])
    with pytest.raises(SystemExit):
        live.backfill(es, "2022-07-23", now=now)


def test_a_failing_model_does_not_drop_the_others(operated, cfg, monkeypatch, tmp_path):
    root, models, _ = operated
    es = type(cfg)(**{**cfg.__dict__, "countries": {"ES": cfg.countries["ES"]}})
    data = synthetic_country("2021-01-01", "2022-08-31")
    gap = data.copy()
    gap.loc["2022-07-22 00:00":"2022-07-22 05:00", "load"] = float("nan")  # older than 48h
    monkeypatch.setattr(live, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(
        live,
        "_recent_frame",
        lambda cfg, code, target, with_weather=True: gap[
            target - pd.Timedelta("21D") : target + pd.Timedelta("23h")
        ],
    )
    live.forecast(es, now=pd.Timestamp("2022-07-25 09:15", tz="UTC"))
    pred = pd.read_csv(tmp_path / "forecasts" / "ES" / "2022-07-26.csv")
    status = json.loads((tmp_path / "runs" / "2022-07-25.json").read_text())["status"]["ES"]
    assert "seasonal_naive" in set(pred["model"]) and "transformer" not in set(pred["model"])
    assert status.startswith("partial:") and "transformer@" in status
