"""Полные окна для N-BEATS и вклады в прогноз на следующие две недели"""

import numpy  as np
import pandas as pd

from neuralforecast                import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models         import NBEATS
from neuralforecast.tsdataset      import TimeSeriesDataset, TimeSeriesLoader

from hw4 import config as hw4
from hw5 import config

KEYS  = ["StockCode", "origin", "step"]
PARTS = ["level", "trend", "seasonality"]


def model_inputs(panel, origin, ds, scale, context=None):
    steps = ds.loc[:origin]

    assert steps.index[-1] == origin

    if context is not None:
        steps = steps.tail(context)

    history = panel.loc[steps.index, scale.index].div(scale)
    history.index = pd.Index(steps.to_numpy(), name="ds")

    if context is not None:
        assert len(history) == context and history.notna().all().all()

    # При обучении stack отбрасывает NaN до первой продажи
    return history.T.rename_axis("unique_id").stack().reset_index(name="y")


def check_windows(nf, history):
    model   = nf.models[0]
    width   = model.input_size + model.h
    lengths = history.groupby("unique_id").size().loc[nf.uids]
    assert lengths.min() >= width
    assert np.array_equal(lengths, np.diff(nf.dataset.indptr))

    # При выравнивании рядов библиотека добавляет нули по краям
    # Проверим маски всех окон, из которых выбирает training_step
    total = 0
    for batch in TimeSeriesLoader(nf.dataset, batch_size=model.batch_size, shuffle=False):
        windows, _, _, selected, _, cols = model._create_windows(batch, step="train")
        mask = windows[:, :, cols.get_loc("available_mask"), 0]
        assert (mask[selected] == 1).all()
        total += len(selected)

    assert total == (lengths - width + 1).sum()

    return total


def fit_model(history, context):
    model = NBEATS(input_size=context, loss=MAE(), **config.NBEATS)
    nf    = NeuralForecast(models=[model], freq=1, local_scaler_type=None)
    nf.fit(df=history, val_size=0)
    blocks = nf.models[0].blocks

    assert [type(block.basis).__name__ for block in blocks] == ["TrendBasis", "SeasonalityBasis"]

    for block in blocks:
        # И полином, и ряд Фурье содержат константу
        assert (block.basis.forecast_basis[0] == 1).all()

    return nf, check_windows(nf, history)


def predict_window(nf, panel, origin, ds, scale):
    model   = nf.models[0]
    history = model_inputs(panel, origin, ds, scale, model.input_size)
    raw     = nf.predict(df=history).rename(columns={"NBEATS": "raw"})

    dataset, ids, last, _ = TimeSeriesDataset.from_df(history)

    assert ids.is_unique and pd.Index(ids).equals(scale.index)
    assert (last == ds.loc[origin]).all()
    assert dataset.min_size == dataset.max_size == model.input_size

    # decompose сохраняет порядок рядов в dataset. Ось 1 -- уровень и два блока.
    parts = model.decompose(dataset=dataset)

    assert parts.shape == (len(ids), len(PARTS), hw4.HORIZON)

    future = ds.loc[origin:].iloc[1:hw4.HORIZON + 1]
    keys   = pd.MultiIndex.from_product([ids, future], names=["unique_id", "ds"])
    values = parts.transpose(0, 2, 1).reshape(-1, len(PARTS))
    result = pd.DataFrame(values, index=keys, columns=PARTS)
    result = result.join(raw.set_index(["unique_id", "ds"]), validate="1:1")

    assert len(result) == len(raw) == len(scale) * hw4.HORIZON
    assert np.isfinite(result.to_numpy()).all()

    result.index.names = ["StockCode", "ds"]
    result = result.astype(float).mul(scale, level="StockCode", axis=0).reset_index()
    result["origin"]     = origin
    result["date"]       = ds.index[result.pop("ds")]
    result["step"]       = (result["date"] - origin).dt.days
    result["correction"] = (-result["raw"]).clip(lower=0)
    result["forecast"]   = result["raw"].clip(lower=0)

    return history, result


def forecast_grid(codes, origins):
    steps = range(1, hw4.CALENDAR_HORIZON + 1)
    return pd.MultiIndex.from_product([codes, origins, steps], names=KEYS)


def add_saturdays(predictions, grid):
    data = predictions.set_index(KEYS).drop(columns="date")
    result = data.reindex(grid).reset_index()
    result["date"] = result["origin"] + pd.to_timedelta(result["step"], unit="D")
    saturday = result["date"].dt.dayofweek == 5
    
    assert result["raw"].isna().equals(saturday)

    result.loc[saturday, data.columns] = 0

    return result
