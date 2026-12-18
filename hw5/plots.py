"""Ошибки на test и разложение двух прогнозов для одного товара"""

import matplotlib.dates  as mdates
import matplotlib.pyplot as plt
import pandas            as pd

from matplotlib.ticker import PercentFormatter


def plot_horizons(by_step):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, column, title in zip(axes, ["mae", "mase"], ["MAE, шт.", "MASE"]):
        for model, data in by_step.groupby("model", sort=False):
            ax.plot(data["step"], data[column], marker=".", label=model)
        ax.axvline(7.5, color="grey", ls=":", lw=1)
        ax.set(title=title, xticks=range(1, 15), xlabel="Шаг прогноза, дней")
        ax.grid(axis="y", alpha=0.25)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.show()


def plot_distribution(by_item):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    ticks = [0, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]
    for ax, column, label in zip(axes, ["mae", "mase"], ["MAE, шт.", "MASE"]):
        for model, data in by_item.groupby("model", sort=False):
            ax.ecdf(data[column], label=model, ls="--" if model == "N-BEATS" else "-")

        # До единицы оставим линейную шкалу, чтобы показать и нулевые ошибки
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(ticks, labels=ticks)
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="lower right")

    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].set_ylabel("Доля товаров с ошибкой не выше x")
    plt.tight_layout()
    plt.show()


@plt.rc_context({"axes.unicode_minus": False})
def plot_windows(panel, forecasts, code, origins, date):
    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row", figsize=(14, 5.5))
    product = forecasts.loc[forecasts["StockCode"] == code]
    group   = product["group"].iloc[0]
    half    = pd.Timedelta(hours=12)
    date    = pd.Timestamp(date)

    for origin, (top, bottom) in zip(origins, axes.T):
        history = panel.loc[:origin, code].tail(14)
        window  = product.loc[product["origin"] == origin].set_index("date").sort_index()
        start, end = window.index[0], window.index[-1]
        saturdays  = pd.date_range(history.index[0], end, freq="W-SAT")

        top.set_title(f"{code} ({group}), прогноз от {origin:%d.%m} на {start:%d.%m} - {end:%d.%m}")
        top.plot(history.index, history, color="#64748b", marker=".", label="История")
        top.plot(window.index, window["actual"], color="#182533", marker="o", ms=4, label="Факт")
        top.plot(window.index, window["forecast"], color="#bc4813", ls="--", marker="x", label="N-BEATS")

        if date in window.index:
            point = window.loc[date]
            value = f"{point.forecast:.3g}".replace(".", ",")
            text  = f"{date:%d.%m}\nфакт {point.actual:g}\nпрогноз {value}"
            x     = 0.59 if date == start else 0.71
            top.annotate(text, (date, point.forecast),
                         xytext=(x, 0.65), textcoords="axes fraction", ha="center",
                         arrowprops={"arrowstyle": "->", "color": "#bc4813"})

        # Соединим пятницу с воскресеньем, а субботние нули отметим отдельно.
        saturday = window.index.isin(saturdays)
        work     = window.loc[~saturday]
        bottom.axhline(0, color="grey", lw=0.8)
        bottom.plot(work.index, work["level"], color="#64748b", marker=".", label="Уровень")
        bottom.plot(work.index, work["trend"], marker="o", ms=4, label="Тренд")
        bottom.plot(work.index, work["seasonality"], marker="^", ms=4, label="Гармоники")
        correction = work.loc[work["correction"] > 0, "correction"]
        if not correction.empty:
            bottom.bar(correction.index, correction, width=0.5, color="#279467", label="Поправка")
            bottom.scatter(correction.index, correction, color="#279467", s=12, zorder=3)

        bottom.scatter(window.index[saturday], window.loc[saturday, "level"],
                       color="#182533", s=20, zorder=3, label="Все вклады в субботу")
        bottom.legend(loc="center left", framealpha=1, edgecolor="none", borderaxespad=2)

        for ax in [top, bottom]:
            ax.axvline(origin + half, color="#606060", ls=":", label="Начало прогноза")
            for sat in saturdays:
                ax.axvspan(sat - half, sat + half, color="#64748b", alpha=0.12)
            ax.grid(axis="y", alpha=0.25)
            ax.margins(x=0.025, y=0.1)

        bottom.set_xticks(pd.date_range(history.index[0], end, freq="3D"))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

    axes[0, 0].set_ylabel("Продажи, шт.")
    axes[1, 0].set_ylabel("Вклад, шт.")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.supxlabel("Дата, 2011 г. (серым выделены субботы)", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    plt.show()
