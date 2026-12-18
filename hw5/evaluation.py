"""Сверка с ДЗ4, проверка суммы вкладов и расчет MAE и MASE"""

import numpy  as np
import pandas as pd

from hw4        import config as hw4
from hw5.models import KEYS, PARTS


def panel_values(panel, dates, codes):
    rows = panel.index.get_indexer(dates)
    cols = panel.columns.get_indexer(codes)

    assert (rows >= 0).all() and (cols >= 0).all()

    return panel.to_numpy()[rows, cols]


def check_sums(data, panel):
    total       = data[PARTS].sum(axis=1)
    raw_error   = (total - data["raw"]).abs()
    final_error = (total + data["correction"] - data["forecast"]).abs()

    # Даже у больших вкладов сумма может быть близка к нулю
    eps = np.finfo(np.float32).eps
    tol = 4 * eps * data[PARTS].abs().sum(axis=1).clip(lower=1)

    assert (raw_error <= tol).all() and (final_error <= tol).all()
    assert (data["forecast"] == data["raw"].clip(lower=0)).all()
    assert (data["correction"] == (-data["raw"]).clip(lower=0)).all()

    expected = panel_values(panel, data["origin"], data["StockCode"])
    expected[data["date"].dt.dayofweek == 5] = 0
    level_error = (data["level"] - expected).abs()

    assert (level_error <= eps * np.maximum(1, expected)).all()

    return {
        "Строк":                      len(data), 
        "Макс. расхождение level":    level_error.max(),
        "Макс. расхождение raw":      raw_error.max(), 
        "Макс. расхождение forecast": final_error.max()
    }


def read_baseline(path, panel):
    saved = pd.read_csv(path, usecols=["model", *KEYS, "date", "p50"],
                        dtype={"StockCode": "string"}, parse_dates=["origin", "date"])
    baseline = saved.loc[saved["model"] == "SeasonalNaive"]

    # Обе недели повторяют последнюю известную неделю
    lag    = np.where(baseline["step"] <= 7, 7, 14)
    source = baseline["date"] - pd.to_timedelta(lag, unit="D")

    assert (source <= baseline["origin"]).all()
    assert np.array_equal(baseline["p50"], panel_values(panel, source, baseline["StockCode"]))

    return baseline.set_index([*KEYS, "date"])["p50"].rename("baseline")


def check_forecasts(data, panel, groups, grid, baseline):
    index = pd.MultiIndex.from_frame(data[[*KEYS, "date"]])
    keys  = index.droplevel("date")

    assert keys.is_unique and len(keys) == len(grid) == len(baseline) and keys.isin(grid).all()
    assert (data["date"] == data["origin"] + pd.to_timedelta(data["step"], unit="D")).all()
    assert (data["group"] == data["StockCode"].map(groups)).all()
    assert data.notna().all().all() and np.isfinite(data.select_dtypes("number")).all().all()
    assert np.array_equal(data["actual"], panel_values(panel, data["date"], data["StockCode"]))
    assert np.array_equal(data["baseline"], baseline.reindex(index))

    saturday = data["date"].dt.dayofweek == 5

    assert saturday.equals(data["step"].isin([2, 9]))

    values = ["actual", "baseline", *PARTS, "raw", "correction", "forecast"]

    assert (data.loc[saturday, values] == 0).all().all()

    return check_sums(data, panel)


def forecast_errors(data, denominator):
    errors = data.melt(id_vars=["StockCode", "group", "step", "actual"],
                       value_vars=["baseline", "forecast"], var_name="model")
    errors["model"] = errors["model"].map({"baseline": "SeasonalNaive", "forecast": "N-BEATS"})
    errors["mae"]   = (errors.pop("actual") - errors.pop("value")).abs()
    errors["mase"]  = errors["mae"] / errors["StockCode"].map(denominator)
    return errors


def metrics(errors, by):
    return errors.groupby([*by, "model"], sort=False).agg(
        n_items=("StockCode", "nunique"), 
        n_rows=("step", "size"),
        mae=("mae", "mean"), 
        mase=("mase", "mean")
    ).reset_index()


def compare_items(by_item, test, groups):
    mae    = by_item.pivot(index="StockCode", columns="model", values="mae")
    delta  = mae["N-BEATS"] - mae["SeasonalNaive"]
    counts = pd.DataFrame({
        "Всего":           1,
        "Победы":          delta < 0,
        "Проигрыши":       delta > 0,
        "Проигрыш < 0,01": delta.between(0, 0.01, inclusive="neither")
    })
    activity = (test > 0).any().map({False: "Без продаж на test", True: "С продажами на test"})
    total    = pd.DataFrame([counts.sum()], index=["Все"])
    rows     = pd.concat([total, counts.groupby(groups).sum(), counts.groupby(activity).sum()])
    rows["Победы, %"]    = 100 * rows["Победы"] / rows["Всего"]
    rows["Проигрыши, %"] = 100 * rows["Проигрыши"] / rows["Всего"]
    return rows


def sales_summary(data, p95):
    actual = data["actual"]
    sales  = np.where(actual > data["StockCode"].map(p95), "Выше P95", "От 1 до P95")
    sales[actual == 0] = "Ноль"
    errors = data.assign(error=(actual - data["forecast"]).abs(),
                         naive=(actual - data["baseline"]).abs())
    return errors.groupby(pd.Index(sales, name="Продажи"), sort=False).agg(
        Строк=("actual", "size"), 
        Факт=("actual", "mean"), 
        Прогноз=("forecast", "mean"),
        MAE_NBEATS=("error", "mean"), 
        MAE_P50=("naive", "mean")
    )


def revisions(data):
    # В соседних окнах на одну дату приходится два прогноза
    indexed = data.set_index(["StockCode", "date"])
    second  = indexed["step"] > 7
    early, late = indexed.loc[second].align(indexed.loc[~second], join="inner")

    assert early.index.is_unique and late.index.is_unique
    assert (late["origin"] - early["origin"] == pd.Timedelta(days=7)).all()
    assert (early["step"] - late["step"] == 7).all() and early["actual"].equals(late["actual"])

    cols = [*PARTS, "correction", "forecast"]
    
    return late[cols] - early[cols]


def component_scores(data, denominator):
    saturday = data["date"].dt.dayofweek == 5
    windows  = data.loc[~saturday].groupby(["StockCode", "origin"])

    assert (windows.size() == hw4.HORIZON).all() and (windows["level"].nunique() == 1).all()

    means = windows[["trend", "seasonality", "raw"]].transform("mean")
    means = means.reindex(data.index, fill_value=0)

    raw, trend, season = data["raw"], data["trend"], data["seasonality"]
    variants = pd.DataFrame({
        "Исходный":             raw,
        "Убрали тренд":         data["level"] + season,
        "Убрали гармоники":     data["level"] + trend,
        "Усреднили тренд":      raw - trend + means["trend"],
        "Усреднили гармоники":  raw - season + means["seasonality"],
        "Усреднили оба вклада": means["raw"]
    }).clip(lower=0)

    assert variants["Исходный"].equals(data["forecast"])
    assert (variants.loc[saturday] == 0).all().all()

    error = variants.sub(data["actual"], axis=0).abs()
    scale = data["StockCode"].map(denominator)
    
    return pd.DataFrame({"MAE": error.mean(), "MASE": error.div(scale, axis=0).mean()})
