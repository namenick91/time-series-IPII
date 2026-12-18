"""Фактические продажи и метрики прогноза"""

import numpy  as np
import pandas as pd

from hw4 import config


def add_actual(predictions, panel, groups):
    # Переведём панель в таблицу с одной строкой на товар и дату
    dates  = predictions["date"].unique()
    actual = panel.loc[dates, groups.index].stack()
    actual = actual.rename("actual").reset_index()

    result = predictions.merge(actual, on=["StockCode", "date"], how="left")
    result["group"] = result["StockCode"].map(groups)

    return result[[
        "model", "StockCode", "group", "origin", "step", "date",
        "actual", "p10", "p50", "p90",
    ]]


def check_forecasts(df, models, groups, origins, dates):
    # Каждая комбинация модели, товара, даты прогноза и шага встречается один раз
    keys = ["model", "StockCode", "origin", "step"]
    assert not df.duplicated(keys).any()
    assert len(df) == len(models) * len(groups) * len(origins) * config.CALENDAR_HORIZON

    assert set(df["model"]) == set(models)
    assert set(df["StockCode"]) == set(groups.index)
    assert set(df["origin"]) == set(origins)
    assert set(df["step"]) == set(range(1, config.CALENDAR_HORIZON + 1))

    expected_dates = df["origin"] + pd.to_timedelta(df["step"], unit="D")
    assert (df["date"] == expected_dates).all()
    assert df["date"].isin(dates).all()
    saturdays = df["date"].dt.dayofweek == 5
    assert (df.loc[saturdays, ["p10", "p50", "p90"]] == 0).all().all()

    assert not df.isna().any().any()
    values = df[["actual", "p10", "p50", "p90"]].to_numpy()
    assert np.isfinite(values).all()
    assert (df["p10"] >= 0).all()
    assert (df["p10"] <= df["p50"]).all()
    assert (df["p50"] <= df["p90"]).all()

    assert (df["group"] == df["StockCode"].map(groups)).all()
    n_actual = df.groupby(["StockCode", "date"])["actual"].nunique()
    assert (n_actual == 1).all()


class ForecastMetrics:
    @staticmethod
    def mae(df):
        error = df["actual"] - df["p50"]
        return error.abs().mean()

    @staticmethod
    def pinball(actual, predicted, q):
        error = actual - predicted
        loss  = np.maximum(q * error, (q - 1) * error)
        return loss.mean()

    @classmethod
    def mean_pinball(cls, df):
        losses = []
        for column, q in zip(["p10", "p50", "p90"], config.QUANTILES):
            losses.append(cls.pinball(df["actual"], df[column], q))
        return np.mean(losses)

    @staticmethod
    def coverage(df):
        inside = (df["p10"] <= df["actual"]) & (df["actual"] <= df["p90"])
        return inside.mean()

    @staticmethod
    def width(df):
        return (df["p90"] - df["p10"]).mean()

    @classmethod
    def scores(cls, df):
        actual = df["actual"]
        return {
            "n_items":    df["StockCode"].nunique(),
            "n_rows":     len(df),
            "mae":        cls.mae(df),
            "pinball_10": cls.pinball(actual, df["p10"], 0.1),
            "pinball_50": cls.pinball(actual, df["p50"], 0.5),
            "pinball_90": cls.pinball(actual, df["p90"], 0.9),
            "coverage":   cls.coverage(df),
            "width":      cls.width(df),
        }

    @classmethod
    def summary(cls, forecasts):
        rows = []
        groups = ["Все"] + sorted(forecasts["group"].unique())

        for group in groups:
            data = forecasts
            if group != "Все":
                data = forecasts.loc[forecasts["group"] == group]

            for model, df in data.groupby("model", sort=False):
                row = {"model": model, "group": group}
                row.update(cls.scores(df))
                rows.append(row)

        return pd.DataFrame(rows)

    @classmethod
    def by_step(cls, forecasts):
        rows = []
        for (model, step), df in forecasts.groupby(["model", "step"], sort=False):
            row = {"model": model, "step": step}
            row.update(cls.scores(df))
            rows.append(row)
        return pd.DataFrame(rows)


def sales_by_group(forecasts):
    rows = []
    for (group, model), data in forecasts.groupby(["group", "model"]):
        zero = data.loc[data["actual"] == 0]
        sold = data.loc[data["actual"] > 0]

        rows.append({
            "Группа":               group,
            "Модель":               model,
            "Нулей, %":             100 * len(zero) / len(data),
            "Интервал [0, 0], %":   100 * (data["p90"] == 0).mean(),
            "MAE на нулях":         ForecastMetrics.mae(zero),
            "MAE при продажах":     ForecastMetrics.mae(sold),
            "Покрытие при продажах, %": 100 * ForecastMetrics.coverage(sold),
            "Ширина при продажах":  ForecastMetrics.width(sold),
        })

    return pd.DataFrame(rows)
