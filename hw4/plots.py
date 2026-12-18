"""Дневные продажи и сравнение двух прогнозов в одном окне"""

import matplotlib.dates  as mdates
import matplotlib.pyplot as plt
import numpy             as np
import pandas            as pd


def plot_demand(demand, p95):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

    # Отдельно покажем нули. Крупные покупки объединим в один столбец.
    bins   = [0, 1, 2, 6, 11, 21, 51, 101, np.inf]
    labels = ["0", "1", "2-5", "6-10", "11-20", "21-50", "51-100", ">100"]
    counts, _ = np.histogram(demand, bins=bins)
    bars = axes[0].bar(labels, 100 * counts / len(demand))
    axes[0].bar_label(bars, fmt="%.1f")
    axes[0].set_title("Спрос на train")
    axes[0].set_ylabel("Доля наблюдений, %")
    axes[0].set_xlabel("Продажи за день, шт.")
    axes[0].margins(y=0.15)

    sold = demand[(demand > 0) & (demand <= p95)]
    axes[1].hist(sold, bins=np.arange(1, p95 + 2) - 0.5)
    axes[1].set_xticks(range(0, int(p95) + 1, 6))
    axes[1].set_title(f"Дни с продажами до P95 включительно ({p95:g} шт.)")
    axes[1].set_ylabel("Кол-во наблюдений")
    axes[1].set_xlabel("Продажи за день, шт.")

    plt.tight_layout()
    plt.show()


def plot_groups(items):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].hist(100 * items["zero_share"], bins=range(0, 101, 5), rwidth=0.95)
    axes[0].set_xlabel("Доля нулевых дней, %")
    axes[0].set_title("Разреженность рядов на train")

    counts = items["group"].value_counts()
    counts = counts[["Редкие", "Средние", "Регулярные"]]
    bars = axes[1].bar(counts.index, counts, width=0.6)
    axes[1].bar_label(bars)
    axes[1].set_title("Распределение товаров по группам")
    axes[1].margins(y=0.15)

    for ax in axes:
        ax.set_ylabel("Кол-во товаров")
    plt.tight_layout()
    plt.show()


def plot_train(train, items, examples):
    fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=True)
    for ax, code in zip(axes, examples):
        sales = train[code].tail(84)  # последние 12 недель
        group = items.loc[code, "group"]
        share = items.loc[code, "share"]
        ax.bar(sales.index, sales, width=0.8)
        ax.set_title(f"{code} · {group} · продажи в {share:.1%} дней на train")
        ax.set_ylabel("Спрос, шт.")
        ax.grid(axis="y", alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()


def plot_horizons(metrics):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    columns = ["mae", "coverage", "width", "pinball_10", "pinball_50", "pinball_90"]
    titles  = ["MAE, шт.", "Покрытие P10-P90, %", "Ширина P10-P90, шт.",
               "Pinball P10", "Pinball P50", "Pinball P90"]

    for ax, column, title in zip(axes.flat, columns, titles):
        for model, df in metrics.groupby("model", sort=False):
            values = df[column]
            if column == "coverage":
                values = 100 * values
            if model == "Zero":
                ax.plot(df["step"], values, ls="--", color="#64748b", label=model)
            else:
                ax.plot(df["step"], values, marker=".", label=model)

        ax.set_title(title)
        ax.set_xticks(metrics["step"].unique())
        ax.axvline(7.5, color="grey", ls=":", lw=1)
        ax.grid(axis="y", alpha=0.25)

    axes[0, 1].axhline(80, color="grey", ls=":", lw=1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Шаг прогноза, дней")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93), h_pad=1.5)
    plt.show()


def plot_window(panel, forecasts, examples, origin):
    fig, axes = plt.subplots(len(examples), 2, sharey="row", figsize=(14, 9))
    window = forecasts.loc[forecasts["origin"] == origin]
    start  = window["date"].min()
    end    = window["date"].max()

    for i, code in enumerate(examples.index):
        group   = examples[code]
        history = panel.loc[:origin, code].tail(21)
        product = window.loc[window["StockCode"] == code]

        for j, name in enumerate(["SeasonalNaive", "DeepAR"]):
            ax     = axes[i, j]
            values = product.loc[product["model"] == name]
            dates  = values["date"]

            ax.plot(history.index, history, color="#64748b", marker=".", label="История")
            ax.axvline(start - pd.Timedelta(hours=12), color="#606060", ls=":", label="Начало прогноза")
            ax.plot(dates, values["actual"], color="#182533", marker="o", ms=4, label="Факт")
            ax.plot(dates, values["p50"], color="#bc4813", ls="--", marker="x", label="P50")
            ax.fill_between(
                dates, values["p10"], values["p90"],
                step="mid", color="#3c95cb", alpha=0.28, label="P10-P90",
            )
            ax.set_title(f"{code} · {group} · {name}")
            ticks = list(pd.date_range(history.index[0], end, freq="7D"))
            ax.set_xticks(ticks + [end])
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            ax.grid(axis="y", alpha=0.25)
            ax.margins(x=0.025, y=0.1)

        axes[i, 0].set_ylabel("Шт. в день")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.supxlabel("Дата, 2011 г.", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=2)
    plt.show()
