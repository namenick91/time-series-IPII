"""Разбиения временных рядов выручки, прогнозы моделей и оценка ошибок"""

import numpy  as np
import pandas as pd

from sklearn.ensemble            import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import SimpleExpSmoothing


class TimeSeriesSplit:
    """
    Формирует разбиения одного ряда с расширяющимся обучающим окном
    """

    def __init__(self, series: pd.Series,
                       *,
                       frequency: str,
                       horizons:  list[int],
                       n_origin:  int):
        self.series   = series
        self.horizons = horizons
        self.n_origin = n_origin

        if series.empty or not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError("Нужен непустой ряд с индексом дат")

        calendar = pd.date_range(series.index[0], periods=len(series), freq=frequency)
        if not series.index.equals(calendar):
            raise ValueError(f"Даты должны идти по порядку с частотой {frequency}")

        if not horizons or min(horizons) < 1:
            raise ValueError("Горизонты должны быть положительными")

        if n_origin < 1:
            raise ValueError("Количество разбиений должно быть положительным")

    def train_test(self, split:   int        = 1,
                         horizon: int | None = None) -> tuple[pd.Series, pd.Series]:
        """
        Возвращает train и test. Разбиения считаем с 1, начиная с самого раннего
        """

        if not 1 <= split <= self.n_origin:
            raise ValueError(f"Номер разбиения должен быть от 1 до {self.n_origin}")

        # Граница train одинакова для короткого и длинного прогноза из одной точки
        max_horizon = max(self.horizons)
        last_cut    = len(self.series) - max_horizon
        first_cut   = last_cut - self.n_origin + 1

        if first_cut < 1:
            raise ValueError("Недостаточно истории для заданных разбиений")

        if horizon is None:
            horizon = max_horizon

        if not 1 <= horizon <= max_horizon:
            raise ValueError(f"Горизонт должен быть от 1 до {max_horizon}")

        cut   = first_cut + split - 1
        train = self.series.iloc[:cut]
        test  = self.series.iloc[cut:cut + horizon]

        return train, test


class NaiveModel:
    """
    Повторяет последний период обучающего ряда
    """

    def __init__(self, period: int = 1):
        self.period       = period
        self._last_period = None

    def fit(self, train: pd.Series) -> "NaiveModel":
        """
        Сохраняет последние period значений train
        """

        if not 1 <= self.period <= len(train):
            raise ValueError(f"Период повтора должен быть от 1 до {len(train)}")

        self._last_period = train.iloc[-self.period:].to_numpy(copy=True)

        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        """
        Повторяет сохранённый период до конца горизонта
        """

        if self._last_period is None:
            raise ValueError("Сначала вызовите fit(train) для NaiveModel")

        values = np.resize(self._last_period, len(dates))

        return pd.Series(values, index=dates, name="Naive")


class SESModel:
    """
    Прогнозирует уровень методом простого экспоненциального сглаживания
    """

    def __init__(self, initialization_method: str = "estimated"):
        self.initialization_method = initialization_method
        self._fitted               = None

    def fit(self, train: pd.Series) -> "SESModel":
        """
        Обучает SES на train
        """

        model = SimpleExpSmoothing(
            train.to_numpy(),
            initialization_method=self.initialization_method,
        )
        self._fitted = model.fit()

        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        """
        Прогнозирует уровень на указанные даты
        """

        if self._fitted is None:
            raise ValueError("Сначала вызовите fit(train) для SESModel")

        values = self._fitted.forecast(len(dates))

        return pd.Series(values, index=dates, name="SES")


class BoostingModel:
    """
    Обучает бустинг на один шаг и строит рекурсивный прогноз
    """

    def __init__(self, lags: list[int],
                       *,
                       use_dayofweek: bool  = False,
                       n_estimators:  int   = 50,
                       max_depth:     int   = 2,
                       learning_rate: float = 0.05,
                       random_state:  int   = 42):
        self.lags          = list(lags)
        self.use_dayofweek = use_dayofweek
        self.n_estimators  = n_estimators
        self.max_depth     = max_depth
        self.learning_rate = learning_rate
        self.random_state  = random_state

        self._model   = None
        self._history = None

    def _feature_row(self, history:  list[float],
                           position: int,
                           date:     pd.Timestamp) -> list[float]:
        """
        Формирует одинаковые признаки для обучения и прогноза
        """

        row = [history[position - lag] for lag in self.lags]
        if self.use_dayofweek:
            row.append(date.dayofweek)

        return row

    def fit(self, train: pd.Series) -> "BoostingModel":
        """
        Формирует лаговые признаки и обучает бустинг на train
        """

        if not self.lags or min(self.lags) < 1 or max(self.lags) >= len(train):
            raise ValueError(f"Лаги бустинга должны быть от 1 до {len(train) - 1}")

        first   = max(self.lags)
        history = train.to_list()
        X_train = []

        for position in range(first, len(train)):
            date = train.index[position]
            row  = self._feature_row(history, position, date)

            X_train.append(row)

        y_train = train.iloc[first:]
        model   = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

        self._model   = model.fit(X_train, y_train)
        self._history = history

        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        """
        Подставляет собственные прогнозы в лаги следующих шагов
        """

        if self._model is None:
            raise ValueError("Сначала вызовите fit(train) для BoostingModel")

        # Прогноз не меняет историю, сохранённую при обучении
        history     = self._history.copy()
        predictions = []

        for date in dates:
            row   = self._feature_row(history, len(history), date)
            value = self._model.predict([row])[0]

            predictions.append(value)
            history.append(value)

        return pd.Series(predictions, index=dates, name="Boosting")


class ForecastMetrics:
    """
    Считает метрики для таблицы прогнозов: 
        строки  -- наблюдения, 
        столбцы -- модели
    """

    @staticmethod
    def _errors(predictions: pd.DataFrame,
                test:        pd.Series) -> pd.DataFrame:
        """
        Проверяет соответствие наблюдений и возвращает ошибки моделей
        """

        if predictions.empty or not predictions.index.equals(test.index):
            raise ValueError("Прогнозы и test должны быть непустыми с одинаковыми индексами")

        return predictions.sub(test, axis=0)

    @staticmethod
    def mae(predictions: pd.DataFrame,
            test:        pd.Series) -> pd.Series:
        """
        Возвращает среднюю абсолютную ошибку каждой модели
        """

        errors = ForecastMetrics._errors(predictions, test)

        return errors.abs().mean()

    @staticmethod
    def rmse(predictions: pd.DataFrame,
             test:        pd.Series) -> pd.Series:
        """
        Возвращает корень из средней квадратичной ошибки каждой модели
        """

        errors = ForecastMetrics._errors(predictions, test)

        return np.sqrt(errors.pow(2).mean())

    @staticmethod
    def mase(predictions: pd.DataFrame,
             test:        pd.Series,
             train:       pd.Series,
             period:      int = 1) -> pd.Series:
        """
        Считает MASE, используя среднюю ошибку наивного прогноза на train
        """

        errors = ForecastMetrics._errors(predictions, test)

        if not 1 <= period < len(train):
            raise ValueError(f"Период должен быть от 1 до {len(train) - 1}")

        scale = train.diff(period).abs().mean()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Масштаб из train должен быть конечным и положительным")

        return errors.abs().mean() / scale
