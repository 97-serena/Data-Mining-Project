"""Render the report's development tenure and churn figure."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, PercentFormatter

from src import data


def summarize_tenure(customers):
    """Return observed counts and churn rates for every recorded tenure month."""
    return customers.groupby("MonthsInService")["churn"].agg(
        Customers="size", Churners="sum", **{"Churn rate": "mean"}
    )


def plot_tenure(summary, development_mean):
    """Plot observed churn in months 6–18, with support for months 11 and 12."""
    window = summary.loc[6:18]
    focus = window.loc[[11, 12]]
    ink, gray, grid, band = "#242424", "#595959", "#dddddd", "#eeeeee"
    style = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.size": 8.6,
        "axes.labelsize": 8.8,
        "axes.edgecolor": gray,
        "axes.linewidth": .55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }

    with plt.rc_context(style):
        fig, axis = plt.subplots(figsize=(6.15, 2.45))
        fig.subplots_adjust(left=.105, right=.985, bottom=.19, top=.96)
        axis.axvspan(10.5, 12.5, facecolor=band, edgecolor="none", zorder=0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=grid, linewidth=.45)
        axis.tick_params(pad=2.5)
        axis.axhline(
            development_mean, color=gray, linewidth=.8, linestyle=(0, (3, 2)),
            label=f"Development mean {development_mean:.1%}",
        )
        axis.plot(window.index, window["Churn rate"], color=ink, linewidth=.95,
                  marker="o", markersize=3.1, markeredgewidth=0, zorder=3)
        axis.scatter(focus.index, focus["Churn rate"], s=23, color=ink, linewidths=0, zorder=4)
        for month, offset, align in ((11, (-6, 5), "right"), (12, (6, 5), "left")):
            rate, count = focus.loc[month, ["Churn rate", "Customers"]]
            axis.annotate(
                f"{rate:.1%}\n$n$ = {int(count):,}", (month, rate), xytext=offset,
                textcoords="offset points", ha=align, fontsize=8.8,
            )
        axis.legend(loc="upper right", frameon=False, handlelength=2.3, fontsize=8.4,
                    borderaxespad=.4, handletextpad=.45)
        axis.set(xlabel="Months in service", ylabel="Churn rate", xlim=(5.5, 18.5), ylim=(0, .56))
        axis.xaxis.set_major_locator(FixedLocator(window.index))
        axis.yaxis.set_major_locator(FixedLocator([0, .1, .2, .3, .4, .5]))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def main():
    development = data.load_train()
    fig = plot_tenure(summarize_tenure(development), development["churn"].mean())
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(
            data.ROOT / "report/figures/training-tenure.pdf",
            metadata={"Title": "Development churn by tenure in months 6–18", "CreationDate": None},
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
