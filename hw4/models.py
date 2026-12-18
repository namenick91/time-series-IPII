"""Недельный seasonal-naive и одна общая DeepAR для всех товаров"""

from math     import ceil
from pathlib  import Path
from tempfile import TemporaryDirectory

import numpy  as np
import pandas as pd

from gluonts.dataset.common      import ListDataset
from gluonts.time_feature        import time_features_from_frequency_str
from gluonts.torch.distributions import NegativeBinomialOutput
from gluonts.torch.model.deepar  import DeepAREstimator
from gluonts.transform.sampler   import NumInstanceSampler
from lightning.pytorch           import seed_everything

from hw4 import config

TIME_FEATURES = time_features_from_frequency_str("D")


def without_saturdays(data):
    return data.loc[data.index.dayofweek != 5]


def model_inputs(panel, origin, item_index, training=False):
    """
    Один срез для обеих моделей. GluonTS принимает ряды разной длины
    """
    history = panel.loc[:origin, item_index.index]
    assert history.index[-1] == origin
    history = without_saturdays(history)

    # При прогнозе заранее известны только календарные признаки
    dates = history.index
    if not training:
        future = pd.date_range(origin + pd.Timedelta(days=1), periods=config.CALENDAR_HORIZON)
        dates  = dates.append(future[future.dayofweek != 5])
    features = np.vstack([feature(dates) for feature in TIME_FEATURES]).astype(np.float32)

    records = []
    for code, number in item_index.items():
        series = history[code].dropna()
        offset = len(history) - len(series)
        # В GluonTS нумеруем шаги подряд, последний шаг истории совпадает с origin
        start = origin - pd.Timedelta(days=len(series) - 1)
        records.append({
            "item_id":           code,
            "feat_static_cat":   [number],
            "feat_dynamic_real": features[:, offset:],
            "start":             start,
            "target":            series.to_numpy(dtype=np.float32),
        })
    return history, ListDataset(records, freq="D")


def forecast_rows(model, code, origin, p10, p50, p90):
    rows = []
    i = 0
    for step in range(1, config.CALENDAR_HORIZON + 1):
        date = origin + pd.Timedelta(days=step)
        if date.dayofweek == 5:
            low, median, high = 0, 0, 0
        else:
            low, median, high = p10[i], p50[i], p90[i]
            i += 1

        rows.append({
            "model":     model,
            "StockCode": code,
            "origin":    origin,
            "step":      step,
            "date":      date,
            "p10":       low,
            "p50":       median,
            "p90":       high,
        })
    assert i == config.HORIZON
    return rows


class SeasonalNaive:
    def fit(self, train):
        train = without_saturdays(train)
        self.corrections = {}
        self.n_windows   = {}

        for code in train.columns:
            sales  = train[code].dropna().to_numpy()
            errors = []

            # Первое окно заканчивается в последний день train
            # Дальше сдвигаемся на неделю назад
            end = len(sales)
            while end >= config.PERIOD + config.HORIZON:
                start  = end - config.HORIZON
                week   = sales[start - config.PERIOD:start]
                actual = sales[start:end]

                forecast = np.concatenate([week, week])
                errors.append(actual - forecast)
                end -= config.PERIOD

            # В каждом столбце ошибки для одного шага прогноза
            q10, q50, q90 = np.quantile(
                errors, config.QUANTILES, axis=0, method="inverted_cdf"
            )
            self.corrections[code] = (q10 - q50, q90 - q50)
            self.n_windows[code]   = len(errors)

        return self

    def predict(self, history):
        origin  = history.index[-1]
        history = without_saturdays(history)
        rows = []

        for code in history.columns:
            week = history[code].tail(config.PERIOD).to_numpy()
            lower, upper = self.corrections[code]

            p50 = np.concatenate([week, week])
            p10 = np.maximum(0, p50 + lower)
            p90 = np.maximum(0, p50 + upper)

            rows.extend(forecast_rows("SeasonalNaive", code, origin, p10, p50, p90))

        return pd.DataFrame(rows)


class DeepAR:
    def __init__(self, context):
        self.context = context

    def fit(self, dataset):
        seed_everything(config.SEED, workers=True, verbose=False)

        # Для обоих контекстов выбираем окна из одного набора допустимых дат
        sampler = NumInstanceSampler(
            N=1,
            min_past=max(config.CONTEXTS) + max(config.LAGS),
            min_future=config.HORIZON,
        )
        with TemporaryDirectory(dir=Path(__file__).parent) as work_dir:
            estimator = DeepAREstimator(
                freq="D",
                prediction_length=config.HORIZON,
                context_length=self.context,
                lags_seq=config.LAGS,
                time_features=[],
                num_feat_dynamic_real=len(TIME_FEATURES),
                distr_output=NegativeBinomialOutput(),
                num_feat_static_cat=1,
                cardinality=[len(dataset)],
                embedding_dimension=[config.EMBEDDING],
                num_parallel_samples=config.SAMPLES,
                train_sampler=sampler,
                batch_size=config.BATCH_SIZE,
                num_batches_per_epoch=ceil(len(dataset) / config.BATCH_SIZE),
                trainer_kwargs={
                    "max_epochs":           config.EPOCHS,
                    "accelerator":          "cpu",
                    "deterministic":        True,
                    "logger":               False,
                    "enable_progress_bar":  False,
                    "enable_model_summary": False,
                    "default_root_dir":     work_dir,
                },
                **config.DEEPAR,
            )
            self.predictor = estimator.train(dataset, cache_data=True)
        return self

    def predict(self, dataset, origin):
        # На одну дату оба варианта контекста получают одинаковый seed
        seed = config.SEED + origin.toordinal()
        seed_everything(seed, workers=True, verbose=False)
        forecasts = self.predictor.predict(dataset, num_samples=config.SAMPLES)

        rows = []
        for forecast in forecasts:
            assert forecast.start_date == origin.to_period("D") + 1
            assert forecast.samples.shape == (config.SAMPLES, config.HORIZON)

            # Строка -- траектория, столбец -- день прогноза
            p10, p50, p90 = np.quantile(
                forecast.samples, config.QUANTILES, axis=0, method="inverted_cdf"
            )
            code = forecast.item_id
            rows.extend(forecast_rows("DeepAR", code, origin, p10, p50, p90))

        return pd.DataFrame(rows)
