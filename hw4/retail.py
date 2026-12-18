"""Подготовка дневных рядов Online Retail"""

from io             import BytesIO
from urllib.request import urlopen
from zipfile        import ZipFile

import numpy  as np
import pandas as pd

from hw1.sales_analysis import SalesAnalysis
from hw4 import config


def load_retail(path):
    if not path.exists():
        url = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
        with urlopen(url, timeout=90) as response:
            archive = BytesIO(response.read())

        path.parent.mkdir(exist_ok=True)
        with ZipFile(archive) as data:
            path.write_bytes(data.read("Online Retail.xlsx"))

    return pd.read_excel(path, dtype={"StockCode": "string", "InvoiceNo": "string"})


def clean_transactions(df_raw):
    # последний день выгружен не полностью
    last_day = df_raw["InvoiceDate"].max().normalize()
    df       = df_raw.loc[df_raw["InvoiceDate"] < last_day]

    # очистка из дз1
    clean = SalesAnalysis.clean_sales(df)

    # доставка, комиссии, ручные операции, образцы и сертификаты
    service_codes = [
        "AMAZONFEE", "B", "BANK CHARGES", "C2", "CRUK",
        "D", "DOT", "M", "POST", "S",
    ]
    code = clean["StockCode"].str.upper()
    service = code.isin(service_codes) | code.str.startswith("GIFT_")

    sales = clean.loc[~service, ["StockCode", "InvoiceDate", "Quantity"]].copy()
    sales["date"] = sales["InvoiceDate"].dt.normalize()

    rows = []
    for name, data in [
        ("Исходная таблица", df_raw),
        ("Без последнего дня", df),
        ("После очистки из ДЗ1", clean),
        ("Без служебных кодов", sales),
    ]:
        quantity = data["Quantity"]
        rows.append({
            "Этап":            name,
            "Строк":           len(data),
            "Кодов":           data["StockCode"].nunique(),
            "Сумма Quantity":  quantity.sum(),
            "Сумма при Quantity > 0": quantity[quantity > 0].sum(),
        })

    return sales, pd.DataFrame(rows)


def daily_panel(sales, calendar):
    daily = sales.groupby(["date", "StockCode"], as_index=False)["Quantity"].sum()
    panel = daily.pivot(index="date", columns="StockCode", values="Quantity")
    panel = panel.reindex(calendar).fillna(0)

    # до первой продажи неизвестно, был ли товар в магазине
    first_sale = sales.groupby("StockCode")["date"].min()
    for code, date in first_sale.items():
        panel.loc[panel.index < date, code] = np.nan

    by_item = sales.groupby("StockCode")["Quantity"].sum()
    by_date = sales.groupby("date")["Quantity"].sum()
    assert panel.index.is_unique and panel.columns.is_unique
    assert panel.index.equals(calendar)
    assert (panel.sum() == by_item).all()
    assert (panel.sum(axis=1) == by_date.reindex(calendar, fill_value=0)).all()
    return panel


def forecast_windows(train_end, validation_end, test_end):
    day     = pd.Timedelta(days=1)
    week    = pd.Timedelta(weeks=1)
    horizon = pd.Timedelta(days=config.CALENDAR_HORIZON)

    # Последнее окно должно целиком помещаться в свою выборку
    val_origins = pd.date_range(train_end, validation_end - horizon, freq=week)
    origins     = pd.date_range(validation_end, test_end - horizon, freq=week)

    rows = []
    for name, dates in [("validation", val_origins), ("test", origins)]:
        for origin in dates:
            rows.append({
                "Выборка": name,
                "origin":  origin,
                "Начало":  origin + day,
                "Конец":   origin + horizon,
            })

    assert val_origins[-1] + horizon == validation_end
    assert origins[-1] + horizon == test_end
    return val_origins, origins, pd.DataFrame(rows)
