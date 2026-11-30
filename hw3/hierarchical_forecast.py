"""Недельная иерархия продаж, прогнозы моделей ДЗ2 и согласование bottom-up"""

import numpy  as np
import pandas as pd


class SalesHierarchy:
    """
    Все продажи -> PARTY BUNTING / остальные позиции -> UK / прочие
    """

    def __init__(self, *, frequency: str):
        if frequency != "W-SUN":
            raise ValueError("В этом эксперименте используются недели W-SUN")

        self.frequency = frequency
        self.stock_code = "47566"

        # Порядок нужен для суммирования снизу вверх
        self.children = {
            "PARTY BUNTING":     ["PARTY: UK",     "PARTY: прочие"],
            "Остальные позиции": ["Остальные: UK", "Остальные: прочие"],
            "Все продажи":       ["PARTY BUNTING", "Остальные позиции"],
        }

        self.nodes = [
            "Все продажи", "PARTY BUNTING", "Остальные позиции",
            "PARTY: UK",   "PARTY: прочие", "Остальные: UK", 
            "Остальные: прочие",
        ]

        self.leaves = self.nodes[3:]
        self.levels = pd.Series(
            ["Общий", "Товарная группа", "Товарная группа"] + ["Конечный"] * 4,
            index=pd.Index(self.nodes, name="Узел"),
            name="Уровень",
        )

    def aggregate(self, sales:    pd.DataFrame,
                        calendar: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Агрегирует очищенные операции независимо для каждого узла
        """

        if sales.empty or sales[["Country", "StockCode", "InvoiceDate"]].isna().any().any():
            raise ValueError("Нужны операции с заполненными страной, кодом и датой")
        
        if not np.isfinite(sales["Revenue"]).all() or sales["Revenue"].lt(0).any():
            raise ValueError("Выручка очищенных операций должна быть конечной и неотрицательной")
        
        if calendar.empty or not calendar.equals(pd.date_range(
            calendar[0], periods=len(calendar), freq=self.frequency,
        )):
            raise ValueError("Нужен непрерывный недельный календарь")

        party = sales["StockCode"].astype("string").eq(self.stock_code)
        uk    = sales["Country"].eq("United Kingdom")

        masks = {
            "Все продажи":        pd.Series(True, index=sales.index),
            "PARTY BUNTING":      party,
            "Остальные позиции": ~party,
            "PARTY: UK":          party & uk,
            "PARTY: прочие":      party & ~uk,
            "Остальные: UK":     ~party & uk,
            "Остальные: прочие": ~party & ~uk,
        }

        series = {}
        for node, mask in masks.items():
            values = sales.loc[mask].resample(
                self.frequency, 
                on="InvoiceDate",
            )["Revenue"].sum()

            series[node] = values.reindex(calendar, fill_value=0)

        return pd.DataFrame(series).rename_axis(index="Дата", columns="Узел")

    def _check_nodes(self, values: pd.DataFrame):
        if values.empty or values.columns.has_duplicates or set(values.columns) != set(self.nodes):
            raise ValueError("Нужна таблица со всеми семью узлами без повторов")
        
        if values.index.has_duplicates or not np.isfinite(values.to_numpy()).all():
            raise ValueError("Нужны уникальные даты и конечные значения узлов")

    def gaps(self, values: pd.DataFrame) -> pd.DataFrame:
        """Возвращает родителя минус сумму его непосредственных детей"""
        self._check_nodes(values)

        differences = {}
        for parent, children in self.children.items():
            differences[parent] = values[parent] - values[children].sum(axis=1)

        return pd.DataFrame(differences).rename_axis(columns="Родитель")

    def bottom_up(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Сохраняет конечные прогнозы и заменяет родителей суммами детей"""
        self._check_nodes(predictions)

        reconciled = predictions[self.nodes].copy()
        for parent, children in self.children.items():
            reconciled[parent] = reconciled[children].sum(axis=1)

        return reconciled


def forecast_nodes(train: pd.DataFrame,
                   dates: pd.DatetimeIndex,
                   *,
                   models: dict) -> pd.DataFrame:
    """
    Обучает готовые модели ДЗ2 на каждом узле; значения test не принимает
    """
    if train.empty or not np.isfinite(train.to_numpy()).all():
        raise ValueError("Нужен непустой train без пропусков и бесконечностей")
    
    if dates.empty or dates[0] <= train.index[-1]:
        raise ValueError("Прогнозные даты должны следовать после train")

    forecasts = {}
    for name, model in models.items():
        node_forecasts = {}
        for node in train.columns:
            model.fit(train[node])
            node_forecasts[node] = model.predict(dates)

        forecasts[name] = pd.DataFrame(node_forecasts)

    return pd.concat(forecasts, axis=1, names=["Модель", "Узел"])
