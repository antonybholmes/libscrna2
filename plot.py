import collections
import math
import os
from typing import Optional

from PIL import Image, ImageFilter
import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn.preprocessing
from sklearn.preprocessing import StandardScaler

ALPHA = 0.8
MARKER_SIZE = 5
BLACK_RGB = (0, 0, 0)

TRANS_GRAY = (0.5, 0.5, 0.5, 0.5)

BLUES = sns.color_palette("Blues", 8)[2:]
GREENS = sns.color_palette("Greens", 8)[2:]

BACKGROUND_SAMPLE_COLOR = [0.75, 0.75, 0.75]
EDGE_COLOR = None  # [0.3, 0.3, 0.3] #'#4d4d4d'
EDGE_WIDTH = 0  # 0.25

DEFAULT_WIDTH = 8
DEFAULT_HEIGHT = 8


LEGEND_PARAMS = {"show": True, "cols": 4, "markerscale": 2}

NORM_3 = matplotlib.colors.Normalize(vmin=-3, vmax=3, clip=True)
NORM_2_5 = matplotlib.colors.Normalize(vmin=-2.5, vmax=2.5, clip=True)

NORM_STD_1 = matplotlib.colors.Normalize(vmin=0, vmax=1, clip=True)

# #0066cf
BWR_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bwr", ["#0066cf", "#ffffff", "#ff0000"]
)
BWR2_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bwr", ["#002266", "#ffffff", "#ff0000"]
)
BWR3_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bwr", ["#0044aa", "#ffffff", "#ff2a2a"]
)


FONT_PATH = "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"
ARIAL_FONT_PATH = FONT_PATH

CLUSTER_101_COLOR = (0.3, 0.3, 0.3)

BLUE_YELLOW_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_yellow", ["#162d50", "#ffdd55"]
)
BLUE_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#162d50", "#afc6e9"]
)
BLUE_GREEN_YELLOW_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bgy", ["#162d50", "#214478", "#217844", "#ffcc00", "#ffdd55"]
)

# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#002255', '#2ca05a', '#ffd42a'])
# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#002255', '#003380', '#2ca05a', '#ffd42a', '#ffdd55'])

# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#003366', '#339966', '#ffff66', '#ffff00')
# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#001a33', '#003366', '#339933', '#ffff66', '#ffff00'])
# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#00264d', '#003366', '#339933', '#e6e600', '#ffff33'])
# BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('bgy', ['#003366', '#40bf80', '#ffff33'])

BGY_ORIG_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bgy", ["#002255", "#003380", "#2ca05a", "#ffd42a", "#ffdd55"]
)

BGY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bgy", ["#003366", "#004d99", "#40bf80", "#ffe066", "#ffd633"]
)

BGY2_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bgy", ["#003366", "#004d99", "#40bf80", "#ffe066", "#ffcc00"]
)

GRAY_PURPLE_YELLOW_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "grey_purple_yellow", ["#e6e6e6", "#3333ff", "#ff33ff", "#ffe066"]
)

GRAY_PURPLE_YELLOW_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "grey_purple_yellow", ["#e6e6e6", "#3333ff", "#ff33ff", "#ffe066"]
)

GYBLGRYL_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "grey_blue_green_yellow", ["#e6e6e6", "#0055d4", "#00aa44", "#ffe066"]
)

OR_RED_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "or_red", matplotlib.cm.OrRd(range(4, 256))
)

BU_PU_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bu_pu", matplotlib.cm.BuPu(range(4, 256))
)

VIRIDIS_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "viridis", matplotlib.cm.viridis(range(0, 240))
)

GRAY_REDS_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "grey_red",
    [
        "#e6e6e6",
        "#ff9999",
        "#ff8080",
        "#ff6666",
        "#ff4d4d",
        "#ff3333",
        "#ff1a1a",
        "#ff0000",
        "#e60000",
        "#cc0000",
    ],
)


def get_colors():
    """
    Make a list of usable colors and include 101 as an entry for
    questionable clusters
    Unassigned colors between 0 and 101 are black
    """
    ret = [(0, 0, 0)] * 102

    c = 0

    # l = list(plt.cm.tab20c.colors)
    # for i, color in enumerate(l):
    #     ret[c] = color
    #     c += 1

    l = list(plt.cm.tab10.colors)
    for i, color in enumerate(l):
        if i == 7 or i == 8:
            continue
        ret[c] = color
        c += 1

    l = list(plt.cm.Dark2.colors)
    for color in l[0:-1]:
        ret[c] = color
        c += 1

    l = list(plt.cm.Set2.colors)
    for color in l[0:-1]:
        ret[c] = color
        c += 1

    l = list(plt.cm.Pastel1.colors)
    for color in l[0:-1]:
        ret[c] = color
        c += 1

    # for i in range(0, 20, 2):
    #     # skip gray
    #     if i == 14:
    #         continue

    #     ret[c] = l[i]
    #     c += 1

    # for i in range(0, 20, 2):
    #     if i == 14:
    #         continue

    #     ret[c] = l[i + 1]
    #     c += 1

    # ret = list(plt.cm.tab10.colors)
    # ret.extend(list(plt.cm.Set3.colors))

    # for color in list(plt.cm.Set3.colors):
    #     ret[c] = color
    #     c += 1

    # for color in list(plt.cm.Pastel1.colors):
    #     ret[c] = color
    #     c += 1

    ret[101] = CLUSTER_101_COLOR

    # ret.extend(list(plt.cm.Dark2.colors))
    # ret.extend(list(plt.cm.Set2.colors))

    return ret  # np.array(ret)


def setup():
    if os.path.exists(FONT_PATH):
        prop = matplotlib.font_manager.FontProperties(fname=FONT_PATH)
        matplotlib.rcParams["font.family"] = prop.get_name()
    else:
        matplotlib.rcParams["font.family"] = "Arial"  # prop.get_name()

    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["font.size"] = 14
    matplotlib.rcParams["mathtext.default"] = "regular"
    matplotlib.rcParams["image.cmap"] = "jet"

    sns.set(font="Arial")
    sns.axes_style({"font.family": ["sans-serif"], "font.sans-serif": ["Arial"]})
    sns.set_style("white")
    sns.set_style("ticks")
    sns.set_style({"axes.facecolor": "none"})


def format_axes(ax, x="", y="", direction="in"):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.minorticks_on()
    ax.get_yaxis().set_tick_params(which="both", direction=direction)
    ax.get_xaxis().set_tick_params(which="both", direction=direction)


def invisible_axes(ax):
    """
    Make axes invisible.

    Parameters
    ----------
    ax :
        Matplotlib ax object.
    """

    #    ax.xaxis.set_visible(False)
    #    ax.yaxis.set_visible(False)
    #    ax.spines['right'].set_visible(False)
    #    ax.spines['top'].set_visible(False)
    #    ax.spines['bottom'].set_visible(False)
    #    ax.spines['left'].set_visible(False)
    ax.axis("off")


def new_ax(
    fig,
    subplot=(1, 1, 1),
    zorder=1,
    root_ax=None,
    sharex=None,
    sharey=None,
    direction="in",
):
    if isinstance(subplot, str):
        if ":" in subplot:
            subplot = tuple(int(c) for c in subplot.split(":"))
        else:
            subplot = tuple(int(c) for c in subplot)
    elif isinstance(subplot, int):
        subplot = tuple(
            (subplot // (10**i)) % 10
            for i in range(math.ceil(math.log(subplot, 10)) - 1, -1, -1)
        )

    if root_ax is not None:
        sharex = root_ax
        sharey = root_ax
        zorder = root_ax.zorder + 10

    ax = fig.add_subplot(
        subplot[0], subplot[1], subplot[2], zorder=zorder, sharex=sharex, sharey=sharey
    )

    ax.patch.set_alpha(0)

    if root_ax is not None:
        invisible_axes(ax)
    else:
        format_axes(ax, direction=direction)

    return ax


def new_base_fig(w=8, h=8):
    if isinstance(w, tuple):
        h = w[1]
        w = w[0]

    fig = plt.figure(figsize=(w, h))

    return fig


def newfig(w=8, h=8, subplot=(1, 1, 1), direction="in"):
    return new_fig(w=w, h=h, subplot=subplot, direction=direction)


def new_fig(w=8, h=8, subplot=111, direction="in"):
    fig = new_base_fig(w, h)

    ax = new_ax(fig, subplot, direction=direction)

    return fig, ax


def grid_size(n):
    return int(np.ceil(np.sqrt(n)))


def polar_fig(w=5, h=5, subplot=111):
    fig = plt.figure(figsize=[w, h])
    # ax = fig.add_subplot(subplot, polar=True)
    return fig


def polar_ax(fig, subplot=111):
    if type(subplot) is tuple:
        ax = fig.add_subplot(subplot[0], subplot[1], subplot[2], polar=True)
    else:
        ax = fig.add_subplot(subplot, polar=True)

    return ax


def polar_clock_ax(fig, subplot=111):
    ax = polar_ax(fig, subplot)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rgrids([], labels=[])
    ax.set_yticklabels([])
    # Set the grid lines at 0 6 radii
    lines, labels = plt.thetagrids(range(0, 360, 60), list(range(0, 6)))
    ax.tick_params(pad=0.5)
    return ax


def format_legend(ax, cols=6, markerscale=None):
    ax.legend(
        bbox_to_anchor=[0, 0.95],
        loc="lower left",
        ncol=cols,
        frameon=False,
        fontsize="small",
        markerscale=markerscale,
        handlelength=1,
        columnspacing=0.5,
    )


def savefig(fig, out, pad=0, dpi=300):
    fig.tight_layout(pad=pad)  # rect=[o, o, w, w])
    plt.savefig(out, dpi=dpi, transparent=True)


def hex_to_RGBA(h):
    if isinstance(h, tuple):
        return h
    if isinstance(h, str):
        h = h.replace("#", "")

        if len(h) == 8:
            return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4, 6))
        else:
            return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
    else:
        return BLACK_RGB


def hex_to_rgba(h):
    if isinstance(h, tuple):
        return h
    if isinstance(h, str):
        return tuple(x / 255 for x in hex_to_RGBA(h))
    else:
        return BLACK_RGB


def parse_colors(colors):
    return [hex_to_rgba(c) for c in colors]


def hex_to_RGB(hexstr):
    """
    Convert hex to rgb.
    """

    hexstr = hexstr.strip("#")

    r, g, b = int(hexstr[:2], 16), int(hexstr[2:4], 16), int(hexstr[4:], 16)

    return (r, g, b)


def hex_to_rgb(hexstr):
    """
    Convert hex to rgb.
    """

    r, g, b = hex_to_RGB(hexstr)

    return (r / 255, g / 255, b / 255)


def get_tint(colors, t):
    if isinstance(colors, str) and colors.startswith("#"):
        colors = hex_to_rgb(colors)

    if isinstance(colors, tuple):
        r = max(0, min(1, (colors[0] + (1 - colors[0]) * t)))
        g = max(0, min(1, (colors[1] + (1 - colors[1]) * t)))
        b = max(0, min(1, (colors[2] + (1 - colors[2]) * t)))

        if len(colors) == 4:
            return (r, g, b, colors[3])
        else:
            return (r, g, b)
    elif isinstance(colors, list):
        ret = []

        for color in colors:
            r = max(0, min(1, (color[0] + (1 - color[0]) * t)))
            g = max(0, min(1, (color[1] + (1 - color[1]) * t)))
            b = max(0, min(1, (color[2] + (1 - color[2]) * t)))

            if len(color) == 4:
                ret.append((r, g, b, color[3]))
            else:
                ret.append((r, g, b))

        return ret
    else:
        return colors


def swarmplot(
    df,
    x=None,
    y=None,
    hue=None,
    width=0.1,
    colors=BLUES,
    linewidth=0,
    size=2,
    orient="v",
    tint=0,
    ax=None,
):
    if ax is None:
        fig, ax = new_fig()

    colors = parse_colors(colors)
    colors = get_tint(colors, tint)

    print(colors)

    sns.swarmplot(
        x=x,
        y=y,
        hue=hue,
        data=df,
        palette=colors,
        size=size,
        linewidth=linewidth,
        orient="v",
        ax=ax,
    )

    return ax


def scatter_clusters(
    x,
    y,
    clusters,
    markers="o",
    marker_size=MARKER_SIZE,
    alpha=ALPHA,
    colors=None,
    edgecolors=None,
    linewidth=1,
    prefix="",
    mode="plot",
    fig=None,
    ax=None,
    sort=True,
    cluster_order=None,
    default_color="#cccccc",
):
    """
    Create a plot of clusters.

    Parameters
    ----------
    x : array
        x coordinates
    y : array
        y coordinates
    mode : str, optional
        Specify how to render plot.
        'plot' - conventional graphics plot
        'text' - use markers to render text at locations using cluster color
        and marker to set the text color and text respectively. Thus a
        blue cluster with marker '1' will have all its points rendered as
        blue '1's rather than points.
    """

    if ax is None:
        fig, ax = new_fig()

    if colors is None:
        colors = get_colors()

    print("cluster_order", cluster_order, marker_size)
    if cluster_order is None:
        if sort:
            cluster_order = list(sorted(clusters["Cluster"].unique()))

            # cluster by size so largest drawn on top
            size_map = collections.defaultdict(set)

            for id in cluster_order:
                s = clusters[clusters["Cluster"] == id].shape[0]
                size_map[s].add(id)

            # plot the largest clusters last
            zorder_map = {}

            for z, s in enumerate(sorted(size_map)):
                zorder_map.update({id: z for id in size_map[s]})

            print(cluster_order)
            print(size_map)
            print(zorder_map)
            # exit(0)

        else:
            cluster_order = []
            used = set()

            zorder_map = {}

            for id in clusters["Cluster"]:
                if id not in used:
                    zorder_map[id] = len(cluster_order)
                    cluster_order.append(id)
                    used.add(id)

        # reverse so last is drawn last e.g draw NA last
        # cluster_order = cluster_order[::-1]

    for i, c in enumerate(cluster_order):
        indices = np.where(clusters["Cluster"] == c)[0]

        n = len(indices)

        label = "{}{} ({:,})".format(prefix, c, n)

        x1 = x[indices]  # np.take(x, indices)
        y1 = y[indices]  # np.take(y, indices)

        if isinstance(colors, dict):
            color = colors.get(c, default_color)
        elif isinstance(colors, list):
            if c == 101:
                # special case where 101 is colored separately
                color = CLUSTER_101_COLOR
            else:
                color = colors[i]
        else:
            # fixed color
            color = colors

        print("scatter", c, color)

        if isinstance(markers, dict) and c in markers:
            marker = markers[c]
        else:
            marker = markers

        if isinstance(edgecolors, dict) and c in edgecolors:
            edgecolor = edgecolors[c]
        else:
            edgecolor = edgecolors

        if mode == "text":
            ax.scatter(
                x1,
                y1,
                color="white",
                s=marker_size,
                marker=marker,
                alpha=alpha,
                label=label,
                zorder=zorder_map[c],  # len(cluster_order) - i,
            )

            for li in range(0, x1.size):
                xl = x1[li]
                yl = y1[li]

                if marker == "s":
                    ax.text(xl, yl, "1", color=edgecolor)
                elif marker == "^":
                    ax.text(xl, yl, "2", color=edgecolor)
                elif marker == "v":
                    ax.text(xl, yl, "3", color=edgecolor)
        else:
            print("scatter", c, color, s)
            ax.scatter(
                x1,
                y1,
                color=color,
                edgecolors=edgecolor,
                linewidths=linewidth,
                s=marker_size,
                marker=marker,
                alpha=alpha,
                label=label,
                zorder=zorder_map[c],  # len(cluster_order) - i,
            )

    return fig, ax


def base_cluster_plot(
    d,
    clusters,
    markers=None,
    marker_size=MARKER_SIZE,
    colors=None,
    edgecolors=EDGE_COLOR,
    linewidth=EDGE_WIDTH,
    dim1=0,
    dim2=1,
    w=8,
    h=8,
    alpha=ALPHA,  # libplot.ALPHA,
    show_axes=True,
    legend=True,
    sort=True,
    cluster_order=None,
    fig=None,
    ax=None,
):
    """
    Create a tsne plot without the formatting

    Parameters
    ----------
    d : Pandas dataframe
        t-sne, umap data
    clusters : Pandas dataframe
        n x 1 table of n cells with a Cluster column giving each cell a
        cluster label.
    marker_size : int, optional
        Marker size
    w : int, optional
        Plot width
    h : int, optional
        Plot height
    alpha : float (0, 1), optional
        Tranparency of markers.
    show_axes : bool, optional, default true
        Whether to show axes on plot
    legend : bool, optional, default true
        Whether to show legend.
    """

    if ax is None:
        fig, ax = new_fig(w=w, h=h)

    print("base_cluster_plot", d.shape, clusters.shape, marker_size)

    scatter_clusters(
        d.iloc[:, dim1].values,
        d.iloc[:, dim2].values,
        clusters,
        colors=colors,
        edgecolors=edgecolors,
        linewidth=linewidth,
        markers=markers,
        alpha=alpha,
        marker_size=marker_size,
        ax=ax,
        cluster_order=cluster_order,
        sort=sort,
    )

    # set_tsne_ax_lim(tsne, ax)

    # libcluster.format_axes(ax)

    if not show_axes:
        invisible_axes(ax)

    legend_params = dict(LEGEND_PARAMS)

    if isinstance(legend, bool):
        legend_params["show"] = legend
    elif isinstance(legend, dict):
        legend_params.update(legend)
    else:
        pass

    if legend_params["show"]:
        format_legend(
            ax, cols=legend_params["cols"], markerscale=legend_params["markerscale"]
        )

    return fig, ax


def create_sample_clusters(tsne, labels):
    """
    Create a cluster data frame from samples.

    Parameters
    ----------
    tsne : pandas.DataFrame
        t-sne table
    labels : list or tuple
        String labels for sample names

    Returns
    -------
    pandas.DataFrame
        Cells with cluster label for which sample they belong to.
    """
    id = -1

    clusters = np.array(["" for i in range(0, tsne.shape[0])], dtype=object)

    for label in labels:
        clusters[tsne.index.str.contains("{}".format(id))] = label
        id -= 1

    df = pd.DataFrame({"Barcode": tsne.index, "Cluster": clusters})
    df = df.set_index("Barcode")

    return df


def scatter(
    x,
    y,
    marker_size=MARKER_SIZE,
    c=None,
    cmap=None,
    norm=None,
    alpha=None,
    marker="o",
    edgecolors="none",
    linewidth=0.25,
    fig=None,
    ax=None,
    label=None,
):
    if ax is None:
        fig, ax = new_fig()

    ax.scatter(
        x,
        y,
        s=marker_size,
        color=c,
        cmap=cmap,
        norm=norm,
        marker=marker,
        alpha=alpha,
        label=label,
        edgecolors=edgecolors,
        linewidth=linewidth,
    )

    return fig, ax


def sample_clusters(clusters, sample_names, sep="-"):
    """
    Create a cluster matrix based on by labelling cells by sample/batch.
    """

    sc = np.array([""] * clusters.shape[0], dtype=object)

    if isinstance(sample_names, dict):
        for sample, id in sample_names.items():
            sc[np.where(clusters.index.str.contains(id))[0]] = sample
    else:
        c = 1

        for s in sample_names:
            id = f"{sep}{c}"
            sc[np.where(clusters.index.str.contains(id))[0]] = s
            c += 1

    df = pd.DataFrame(sc, index=clusters.index, columns=["Cluster"])

    return df


def create_cluster_samples(
    tsne_umi_log2,
    clusters,
    sample_names,
    name,
    method="tsne",
    format="png",
    dir=".",
    w=16,
    h=16,
    legend=True,
):
    sc = sample_clusters(clusters, sample_names)

    create_cluster_plot(
        tsne_umi_log2,
        sc,
        name,
        method=method,
        format=format,
        dir=dir,
        w=w,
        h=w,
        legend=legend,
    )


def separate_cluster(
    tsne,
    clusters,
    cluster,
    color="black",
    background=BACKGROUND_SAMPLE_COLOR,
    show_background=True,
    add_titles=True,
    size=4,
    alpha=ALPHA,
    marker_size=MARKER_SIZE,
    edgecolors="white",
    linewidth=EDGE_WIDTH,
    outline=False,
    fig=None,
    ax=None,
):
    """
    Plot a cluster separately to highlight where the samples are

    Parameters
    ----------
    tsne : Pandas dataframe
        Cells x tsne tsne data. Columns should be labeled 'TSNE-1', 'TSNE-2' etc
    cluster : int
        Clusters in
    colors : list, color
        Colors of points
    add_titles : bool
        Whether to add titles to plots
    w: int, optional
        width of new ax.
    h: int, optional
        height of new ax.

    Returns
    -------
    fig : Matplotlib figure
        A new Matplotlib figure used to make the plot
    ax : Matplotlib axes
        Axes used to render the figure
    """

    if ax is None:
        fig, ax = new_fig(size, size)

    # print('Label {}'.format(l))
    idx1 = np.where(clusters["Cluster"] == cluster)[0]
    idx2 = np.where(clusters["Cluster"] != cluster)[0]

    # Plot background points
    if show_background:
        x = tsne.iloc[idx2, 0]
        y = tsne.iloc[idx2, 1]

        scatter(
            x,
            y,
            c=[background],
            ax=ax,
            edgecolors="none",  # bgedgecolor,
            linewidth=linewidth,
            marker_size=marker_size,
        )

    # Plot cluster over the top of the background

    x = tsne.iloc[idx1, 0]
    y = tsne.iloc[idx1, 1]

    # print('sep', cluster, color)

    color = color  # + '7f'

    scatter(
        x,
        y,
        c=color,
        ax=ax,
        edgecolors="none",
        linewidth=linewidth,
        marker_size=marker_size,  # edgecolors,
    )

    # if outline:
    #    cluster_outline(tsne, cluster, clusters, ax=ax)

    if add_titles:
        if isinstance(cluster, int):
            prefix = "C"
        else:
            prefix = ""

        ax.set_title("{}{} ({:,})".format(prefix, cluster, len(idx1)), color=color)

    ax.axis("off")  # libplot.invisible_axes(ax)

    return fig, ax


def separate_clusters(
    tsne,
    clusters,
    name,
    colors=None,
    size=4,
    add_titles=True,
    type="tsne",
    format="pdf",
):
    """
    Plot each cluster into its own plot file.
    """

    ids = list(sorted(set(clusters["Cluster"])))

    indices = np.array(list(range(0, len(ids))))

    if colors is None:
        colors = get_colors()

    for i in indices:
        print("index", i)
        cluster = ids[i]

        if isinstance(colors, dict):
            color = colors[cluster]
        elif isinstance(colors, list):
            if cluster < len(colors):
                # np.where(clusters['Cluster'] == cluster)[0]]
                color = colors[i]
            else:
                color = CLUSTER_101_COLOR
        else:
            color = "black"

        fig, ax = separate_cluster(
            tsne, clusters, cluster, color=color, add_titles=add_titles, size=size
        )

        out = "{}_sep_clust_{}_c{}.{}".format(type, name, cluster, format)

        print("Creating", out, "...")

        savefig(fig, out)
        savefig(fig, "tmp.png")
        plt.close(fig)


def cluster_grid(
    tsne, clusters, colors=None, cols=-1, size=5, add_titles=True, order=None
):
    """
    Plot each cluster separately to highlight where the samples are

    Parameters
    ----------
    tsne : Pandas dataframe
        Cells x tsne tsne data. Columns should be labeled 'TSNE-1', 'TSNE-2' etc
    clusters : DataFrame
        Clusters in
    colors : list, color
        Colors of points
    add_titles : bool
        Whether to add titles to plots
    plot_order: list, optional
        List of cluster ids in the order they should be rendered

    Returns
    -------
    fig : Matplotlib figure
        A new Matplotlib figure used to make the plot
    """

    if order is None:
        order = list(sorted(set(clusters["Cluster"])))

    order = np.array(order)

    n = order.size

    if cols == -1:
        cols = int(np.ceil(np.sqrt(n)))

    rows = int(np.ceil(n / cols))

    w = size * cols
    h = size * rows

    fig = new_base_fig(w=w, h=h)

    if colors is None:
        colors = get_colors()

    # Where to plot figure
    pc = 1

    for i, cluster in enumerate(order):
        # look up index for color purposes
        # i = np.where(ids == cluster)[0][0]

        if isinstance(colors, dict):
            color = colors.get(cluster, "black")
        elif isinstance(colors, list):
            # i = cluster - 1
            if i < len(colors):
                # colors[cid - 1] #colors[i] #np.where(clusters['Cluster'] == cluster)[0]]
                color = colors[i]
            else:
                color = "black"
        else:
            color = "black"

        ax = new_ax(fig, subplot=(rows, cols, pc))

        separate_cluster(
            tsne, clusters, cluster, color=color, add_titles=add_titles, ax=ax
        )

        #        idx1 = np.where(clusters['Cluster'] == cluster)[0]
        #        idx2 = np.where(clusters['Cluster'] != cluster)[0]
        #
        #        # Plot background points
        #
        #
        #
        #        x = tsne.iloc[idx2, 0]
        #        y = tsne.iloc[idx2, 1]
        #        libplot.scatter(x, y, c=BACKGROUND_SAMPLE_COLOR, ax=ax)
        #
        #        # Plot cluster over the top of the background
        #
        #        x = tsne.iloc[idx1, 0]
        #        y = tsne.iloc[idx1, 1]
        #
        #        if isinstance(colors, dict):
        #            color = colors[cluster]
        #        elif isinstance(colors, list):
        #            color = colors[i]
        #        else:
        #            color = 'black'
        #
        #        libplot.scatter(x, y, c=color, ax=ax)
        #
        #        if add_titles:
        #            if isinstance(cluster, int):
        #                prefix = 'C'
        #            else:
        #                prefix = ''
        #
        #            ax.set_title('{}{} ({:,})'.format(prefix, cluster, len(idx1)), color=color)
        #
        #
        #        libplot.invisible_axes(ax)

        pc += 1

    return fig


def create_cluster_grid(
    tsne,
    clusters,
    name,
    colors=None,
    cols=-1,
    size=5,
    add_titles=True,
    order=None,
    method="tsne",
    dir=".",
    out=None,
):
    fig = cluster_grid(
        tsne,
        clusters,
        colors=colors,
        cols=cols,
        size=size,
        add_titles=add_titles,
        order=order,
    )

    if out is None:
        out = "{}/{}_{}_separate_clusters.png".format(dir, method, name)

    savefig(fig, out, pad=0)
    # libplot.savefig(fig, '{}/tsne_{}separate_clusters.pdf'.format(dir, name))


# def base_cluster_plot_outline(
#     out,
#     d,
#     clusters,
#     s=MARKER_SIZE,
#     colors=None,
#     edgecolors=EDGE_COLOR,
#     linewidth=EDGE_WIDTH,
#     dim1=0,
#     dim2=1,
#     w=8,
#     alpha=ALPHA,  # libplot.ALPHA,
#     show_axes=True,
#     legend=True,
#     sort=True,
#     outline=True,
# ):
#     cluster_order = list(sorted(set(clusters["Cluster"])))

#     im_base = imagelib.new(w * 300, w * 300)

#     for i in range(0, len(cluster_order)):
#         print("index", i, cluster_order[i])
#         cluster = cluster_order[i]

#         if isinstance(colors, dict):
#             color = colors[cluster]
#         elif isinstance(colors, list):
#             if cluster < len(colors):
#                 # np.where(clusters['Cluster'] == cluster)[0]]
#                 color = colors[i]
#             else:
#                 color = "black"
#         else:
#             color = "black"

#         fig, ax = separate_cluster(
#             d,
#             clusters,
#             cluster,
#             color=color,
#             size=w,
#             s=s,
#             linewidth=linewidth,
#             add_titles=False,
#         )
#         # get x y lim
#         xlim = ax.get_xlim()
#         ylim = ax.get_ylim()

#         fig, ax = separate_cluster(
#             d,
#             clusters,
#             cluster,
#             color=color,
#             size=w,
#             s=s,
#             linewidth=linewidth,
#             add_titles=False,
#             show_background=False,
#         )
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#         if not show_axes:
#             invisible_axes(ax)

#         legend_params = dict(LEGEND_PARAMS)

#         if isinstance(legend, bool):
#             legend_params["show"] = legend
#         elif isinstance(legend, dict):
#             legend_params.update(legend)
#         else:
#             pass

#         if legend_params["show"]:
#             format_legend(
#                 ax, cols=legend_params["cols"], markerscale=legend_params["markerscale"]
#             )

#         invisible_axes(ax)

#         tmp = "tmp{}.png".format(i)

#         savefig(fig, tmp)

#         plt.close(fig)

#         # Open image
#         #        im = imagelib.open(tmp)
#         #        im_no_bg = imagelib.remove_background(im)
#         #        im_smooth = imagelib.smooth_edges(im_no_bg)
#         #        imagelib.paste(im_no_bg, im_smooth, inplace=True)
#         #        imagelib.save(im_no_bg, 'smooth.png')
#         #        imagelib.paste(im_base, im_no_bg, inplace=True)

#         im = imagelib.open(tmp)

#         if outline:
#             im_no_bg = imagelib.remove_background(im)
#             im_edges = imagelib.edges(im)
#             im_outline = imagelib.paste(im, im_edges)  # im_no_bg
#             im_smooth = imagelib.smooth(im_outline)

#             imagelib.save(im_smooth, "smooth.png")  # im_smooth
#             imagelib.paste(im_base, im_smooth, inplace=True)
#         else:
#             imagelib.paste(im_base, im, inplace=True)

#     #        # find gray areas and mask
#     #        im_data = np.array(im1.convert('RGBA'))
#     #
#     #        r = im_data[:, :, 0]
#     #        g = im_data[:, :, 1]
#     #        b = im_data[:, :, 2]
#     #
#     #        grey_areas = (r < 255) & (r > 200) & (g < 255) & (g > 200) & (b < 255) & (b > 200)
#     #
#     #        d = im_data[np.where(grey_areas)]
#     #        d[:, :] = [255, 255, 255, 0]
#     #        im_data[np.where(grey_areas)] = d
#     #
#     #        im2 = Image.fromarray(im_data)
#     #
#     #        # Edge detect on what is left (the clusters)
#     #        im_edges = im2.filter(ImageFilter.FIND_EDGES)
#     #
#     #        im_smooth = im_edges.filter(ImageFilter.SMOOTH)
#     #
#     #        # paste outline onto clusters
#     #        im2.paste(im_smooth, (0, 0), im_smooth)
#     #
#     #        # overlay edges on top of original image to highlight cluster
#     #        im_base.paste(im2, (0, 0), im2)
#     # break

#     imagelib.save(im_base, out)


def cluster_plot(
    tsne,
    clusters,
    dim1: int = 0,
    dim2: int = 1,
    markers: str = "o",
    marker_size=MARKER_SIZE,
    colors=None,
    w: int = 8,
    h: int = 8,
    legend: bool = True,
    show_axes: bool = False,
    sort: bool = True,
    cluster_order=None,
    fig=None,
    ax=None,
    out: Optional[str] = None,
    dpi: int = 300,
):
    fig, ax = base_cluster_plot(
        tsne,
        clusters,
        markers=markers,
        colors=colors,
        dim1=dim1,
        dim2=dim2,
        marker_size=marker_size,
        w=w,
        h=h,
        cluster_order=cluster_order,
        legend=legend,
        sort=sort,
        show_axes=show_axes,
        fig=fig,
        ax=ax,
    )

    # libtsne.tsne_legend(ax, labels, colors)
    # format_simple_axes(ax, title="t-SNE")
    # format_legend(ax, cols=6, markerscale=2)

    if out is not None:
        savefig(fig, out, dpi=dpi)

    return fig, ax


def create_cluster_plot(
    d,
    clusters,
    name="umap",
    dim1=0,
    dim2=1,
    method="tsne",
    markers="o",
    marker_size=MARKER_SIZE,
    w=8,
    h=8,
    colors=None,
    legend=True,
    sort=True,
    show_axes=False,
    ax=None,
    cluster_order=None,
    format="png",
    dir=".",
    out=None,
):
    if out is None:
        # libtsne.get_tsne_plot_name(name))
        out = "{}/{}_{}.{}".format(dir, method, name, format)

    print(out, marker_size)

    return cluster_plot(
        d,
        clusters,
        dim1=dim1,
        dim2=dim2,
        markers=markers,
        colors=colors,
        marker_size=marker_size,
        w=w,
        h=h,
        cluster_order=cluster_order,
        show_axes=show_axes,
        legend=legend,
        sort=sort,
        out=out,
    )


def create_merge_cluster_info(
    clusters, name, sample_names=("RK10001", "RK10002"), dir="."
):
    """
    Summarizes how many samples are in each cluster and from which experiment
    they came.

    Parameters
    ----------
    clusters : DataFrame
        table of clusters.
    name : str
        prefix for file output
    """

    cids = list(sorted(set(clusters["Cluster"].tolist())))

    samples = np.array([""] * clusters.shape[0], dtype=object)

    if isinstance(sample_names, dict):
        for sample, id in sample_names.items():
            if isinstance(id, list):
                for x in id:
                    samples[clusters.index.str.contains(x)] = sample
            else:
                samples[clusters.index.str.contains(id)] = sample
    else:
        for i in range(0, len(sample_names)):
            id = f".{i + 1}"
            samples[clusters.index.str.contains(id)] = sample_names[i]

    size_map = {}
    cluster_sample_sizes = collections.defaultdict(lambda: collections.defaultdict(int))

    for cid in cids:
        size_map[cid] = clusters[clusters["Cluster"] == cid]["Cluster"].shape[0]

        if isinstance(sample_names, dict):
            for sample, id in sample_names.items():
                if isinstance(id, list):
                    cluster_sample_sizes[cid][sample] = np.sum(
                        [
                            clusters[
                                (clusters["Cluster"] == cid)
                                & clusters.index.str.contains(x)
                            ].shape[0]
                            for x in id
                        ]
                    )
                else:
                    cluster_sample_sizes[cid][sample] = clusters[
                        (clusters["Cluster"] == cid) & clusters.index.str.contains(id)
                    ].shape[0]
        else:
            for i in range(0, len(sample_names)):
                id = f"-{i + 1}"
                # count how many cells are in each cluster for each sample
                cluster_sample_sizes[cid][sample_names[i]] = clusters[
                    (clusters["Cluster"] == cid) & clusters.index.str.contains(id)
                ].shape[0]

    sample_counts = np.zeros((clusters.shape[0], len(sample_names)), dtype=int)
    sizes = np.zeros(clusters.shape[0], dtype=int)

    for i in range(0, clusters.shape[0]):
        cs = cluster_sample_sizes[clusters["Cluster"][i]]

        if isinstance(sample_names, dict):
            for j, sample in enumerate(sorted(sample_names)):
                sample_counts[i, j] = cs[sample]
        else:
            for j in range(0, len(sample_names)):
                sample_counts[i, j] = cs[sample_names[j]]

        sizes[i] = size_map[clusters["Cluster"][i]]

    df = pd.DataFrame(
        {
            "Barcode": clusters.index,
            "Cluster": clusters["Cluster"],
            "Sample": samples,
            "Size": sizes,
        }
    )

    if isinstance(sample_names, dict):
        for i, sample in enumerate(sorted(sample_names)):
            df[f"Count {sample}"] = sample_counts[:, i]
    else:
        for i in range(0, len(sample_names)):
            df[f"Count {sample_names[i]}"] = sample_counts[:, i]

    # df = df[['Barcode', 'Cluster', 'Sample', '{} count'.format(sample_names[0]), '{} count'.format(sample_names[1]), 'Size']]
    df.to_csv(f"{dir}/{name}_cell_cluster_info.txt", sep="\t", header=True, index=False)

    # table of cluster sizes

    sample_counts = np.zeros((len(cids), len(sample_names)), dtype=int)
    sizes = np.zeros(len(cids), dtype=int)

    for i in range(0, len(cids)):
        c = cids[i]

        cs = cluster_sample_sizes[c]

        if isinstance(sample_names, dict):
            for j, sample in enumerate(sorted(sample_names)):
                sample_counts[i, j] = cs[sample]
        else:
            for j in range(0, len(sample_names)):
                sample_counts[i, j] = cs[sample_names[j]]

        sizes[i] = size_map[c]

    df = pd.DataFrame({"Cluster": cids, "Size": sizes})

    if isinstance(sample_names, dict):
        for i, sample in enumerate(sorted(sample_names)):
            df["Count {}".format(sample)] = sample_counts[:, i]
    else:
        for i in range(0, len(sample_names)):
            df[f"Count {sample_names[i]}"] = sample_counts[:, i]

    # df = df[['Barcode', 'Cluster', 'Sample', '{} count'.format(sample_names[0]), '{} count'.format(sample_names[1]), 'Size']]
    df.to_csv(f"{dir}/{name}_cluster_info.txt", sep="\t", header=True, index=False)


def scale(d, clip=None, min=None, max=None, axis=1):
    # StandardScaler().fit_transform(d.T)
    sd = sklearn.preprocessing.scale(d, axis=axis)

    # sd = sd.T

    if isinstance(clip, float) or isinstance(clip, int):
        max = abs(clip)
        min = -max

    if isinstance(min, float) or isinstance(min, int):
        print("scale min", min)
        sd[np.where(sd < min)] = min

    if isinstance(max, float) or isinstance(max, int):
        print("scale max", max)
        sd[np.where(sd > max)] = max

    return pd.DataFrame(sd, index=d.index, columns=d.columns)


def min_max_scale(d, data_range=None, feature_range=(0, 1), axis=1):
    if axis == 1:
        d = d.T

    if data_range is None:
        data_range = (d.min(axis=0), d.max(axis=0))

    dr_min, dr_max = data_range

    if isinstance(dr_min, int) or isinstance(dr_min, float):
        dr_min = np.array([dr_min] * d.shape[1])

    if isinstance(dr_max, int) or isinstance(dr_max, float):
        dr_max = np.array([dr_max] * d.shape[1])

    std = (d - dr_min) / (dr_max - dr_min)
    scaled = std * (feature_range[1] - feature_range[0]) + feature_range[0]

    if axis == 1:
        scaled = scaled.T

    return scaled

    # m = d.min(axis=1)
    # std = (d - m) / (d.max(axis=1) - m)
    # scaled = std * (max - min) + min

    # return scaled

    # if axis == 0:
    #     return pd.DataFrame(MinMaxScaler(feature_range=(min, max)).fit_transform(d), index=d.index, columns=d.columns)
    # else:
    #     return pd.DataFrame(MinMaxScaler(feature_range=(min, max)).fit_transform(d.T).T, index=d.index, columns=d.columns)


def get_gene_names(data):
    ids = []
    genes = []

    for idx in data.index.values:
        if ";" in idx:
            id, gene = idx.split(";")[0:2]
            ids.append(id)
            genes.append(gene)
        else:
            ids.append(idx)
            genes.append(idx)

    return np.array(ids), np.array(genes)


def get_gene_ids(data, genes, ids=None, gene_names=None):
    """
    For a given gene list, get all of the transcripts.

    Parameters
    ----------
    data : DataFrame
        data table containing and index
    genes : list
        List of strings of gene ids
    ids : Index, optional
        Index of gene ids
    gene_names : Index, optional
        Index of gene names

    Returns
    -------
    list
        list of tuples of (index, gene_id, gene_name)
    """

    if ids is None:
        ids, gene_names = get_gene_names(data)

    ret = []

    for g in genes:
        indexes = np.where(ids == g)[0]

        if indexes.size > 0:
            for index in indexes:
                ret.append((index, ids[index], gene_names[index]))
        else:
            # if id does not exist, try the gene names
            indexes = np.where(gene_names == g)[0]

            for index in indexes:
                ret.append((index, ids[index], gene_names[index]))

    return ret


def add_colorbar(fig, cmap, x1=None, x2=None, norm=None):
    cax = fig.add_axes([0.8, 0.05, 0.15, 0.02], zorder=100)
    cb = matplotlib.colorbar.ColorbarBase(
        cax, cmap=cmap, ticks=[0, 1.0], orientation="horizontal"
    )

    if x1 is None:
        if norm is not None:
            x1 = norm.vmin
        else:
            x1 = 0

    if x2 is None:
        if norm is not None:
            x2 = norm.vmax
        else:
            x2 = 1

    cb.set_ticklabels([x1, x2])
    cb.outline.set_linewidth(0.1)
    cb.ax.tick_params(width=0.1, length=0)


def base_expr_plot(
    data,
    exp,
    dim=[1, 2],
    cmap=plt.cm.plasma,
    marker="o",
    edgecolors=EDGE_COLOR,
    linewidth=1,
    marker_size=MARKER_SIZE,
    alpha=1,
    w=DEFAULT_WIDTH,
    h=DEFAULT_HEIGHT,
    fig=None,
    ax=None,
    norm=None,
):  # plt.cm.plasma):
    """
    Base function for creating an expression plot for T-SNE/2D space
    reduced representation of data.

    Parameters
    ----------
    data : Pandas dataframe
        features x dimensions, e.g. rows are cells and columns are tsne dimensions
    exp : numpy array
        expression values for each data point so it must have the same number
        of elements as data has rows.
    d1 : int, optional
        First dimension being plotted (usually 1)
    d2 : int, optional
        Second dimension being plotted (usually 2)
    fig : matplotlib figure, optional
        Supply a figure object on which to render the plot, otherwise a new
        one is created.
    ax : matplotlib ax, optional
        Supply an axis object on which to render the plot, otherwise a new
        one is created.
    norm : Normalize, optional
        Specify how colors should be normalized

    Returns
    -------
    fig : matplotlib figure
        If fig is a supplied argument, return the supplied figure, otherwise
        a new figure is created and returned.
    ax : matplotlib axis
        If ax is a supplied argument, return this, otherwise create a new
        axis and attach to figure before returning.
    """

    if ax is None:
        fig, ax = new_fig(w=w, h=h)

    # if norm is None and exp.min() < 0:
    # norm = matplotlib.colors.Normalize(vmin=-3, vmax=3, clip=True)

    if norm is None:
        norm = NORM_3

    # Sort by expression level so that extreme values always appear on top
    idx = np.argsort(exp)  # np.argsort(abs(exp))  # np.argsort(exp)

    print(data.shape, idx, dim)

    x = data.iloc[idx, dim[0] - 1].values  # data['{}-{}'.format(t, d1)][idx]
    y = data.iloc[idx, dim[1] - 1].values  # data['{}-{}'.format(t, d2)][idx]
    e = exp[idx]

    # if (e.min() == 0):
    # print('Data does not appear to be z-scored. Transforming now...')
    # zscore
    # e = (e - e.mean()) / e.std()

    # print(e.min(), e.max())

    # z-score
    # e = (e - e.mean()) / e.std()

    # limit to 3 std for z-scores
    # e[e < -3] = -3
    # e[e > 3] = 3

    ax.scatter(
        x,
        y,
        c=e,
        s=marker_size,
        marker=marker,
        alpha=alpha,
        cmap=cmap,
        norm=norm,
        edgecolors="none",  # edgecolors,
        linewidth=linewidth,
    )

    #    for i in range(0, x.size):
    #        en = norm(e[i])
    #        color = cmap(int(en * cmap.N))
    #        color = np.array(color)
    #
    #        c1 = color.copy()
    #        c1[-1] = 0.5
    #
    #        #print(c1)
    #
    #        ax.scatter(x[i],
    #               y[i],
    #               c=[c1],
    #               s=s,
    #               marker=marker,
    #               edgecolors='none', #edgecolors,
    #               linewidth=linewidth)
    #
    #
    #
    #        mean = color.mean()
    #
    #        #print(x[i], y[i], mean)
    #
    #        #if mean > 0.5:
    #        ax.scatter(x[i],
    #               y[i],
    #               c='#ffffff00',
    #               s=s,
    #               marker=marker,
    #               norm=norm,
    #               edgecolors=[color],
    #               linewidth=linewidth)

    # format_axes(ax, title=t)

    return fig, ax


def expr_plot(
    data,
    exp,
    dim=[1, 2],
    cmap=plt.cm.magma,
    marker="o",
    marker_size=MARKER_SIZE,
    alpha=1,
    edgecolors=EDGE_COLOR,
    linewidth=EDGE_WIDTH,
    w=DEFAULT_WIDTH,
    h=DEFAULT_HEIGHT,
    show_axes=False,
    fig=None,
    ax=None,
    norm=None,
    colorbar=False,
):  # plt.cm.plasma):
    """
    Creates a base expression plot and adds a color bar.
    """

    is_first = False

    if ax is None:
        fig, ax = new_fig(w, h)
        is_first = True

    base_expr_plot(
        data,
        exp,
        dim=dim,
        marker_size=marker_size,
        marker=marker,
        edgecolors=edgecolors,
        linewidth=linewidth,
        alpha=alpha,
        cmap=cmap,
        norm=norm,
        w=w,
        h=h,
        ax=ax,
    )

    # if colorbar or is_first:
    if colorbar:
        add_colorbar(fig, cmap, norm=norm)
        # format_simple_axes(ax, title=t)

    if not show_axes:
        invisible_axes(ax)

    return fig, ax


# def expr_plot(tsne,
#                   exp,
#                   d1=1,
#                   d2=2,
#                   x1=None,
#                   x2=None,
#                   cmap=BLUE_YELLOW_CMAP,
#                   marker='o',
#                   s=MARKER_SIZE,
#                   alpha=EXPR_ALPHA,
#                   out=None,
#                   fig=None,
#                   ax=None,
#                   norm=None,
#                   w=libplot.DEFAULT_WIDTH,
#                   h=libplot.DEFAULT_HEIGHT,
#                   colorbar=True): #plt.cm.plasma):
#    """
#    Creates a basic t-sne expression plot.
#
#    Parameters
#    ----------
#    data : pandas.DataFrame
#        t-sne 2D data
#    """
#
#    fig, ax = expr_plot(tsne,
#                        exp,
#                        t='TSNE',
#                        d1=d1,
#                        d2=d2,
#                        x1=x1,
#                        x2=x2,
#                        cmap=cmap,
#                        marker=marker,
#                        s=s,
#                        alpha=alpha,
#                        fig=fig,
#                        ax=ax,
#                        norm=norm,
#                        w=w,
#                        h=h,
#                        colorbar=colorbar)
#
#    set_tsne_ax_lim(tsne, ax)
#
#    libplot.invisible_axes(ax)
#
#    if out is not None:
#        libplot.savefig(fig, out, pad=0)
#
#    return fig, ax


def get_gene_data(data, g, ids=None, gene_names=None):
    if ids is None:
        ids, gene_names = get_gene_names(data)

    if isinstance(g, list):
        g = np.array(g)

    if isinstance(g, np.ndarray):
        idx = np.where(np.isin(ids, g))[0]

        if idx.size < 1:
            # if id does not exist, try the gene names
            idx = np.where(np.isin(gene_names, g))[0]

            if idx.size < 1:
                return None
    else:
        idx = np.where(ids == g)[0]

        if idx.size > 0:
            # if id exists, pick the first
            idx = idx[0]
        else:
            # if id does not exist, try the gene names
            idx = np.where(gene_names == g)[0]

            if idx.size > 0:
                idx = idx[0]
            else:
                return None

    return data.iloc[idx, :].values


def genes_expr(
    data,
    tsne,
    genes,
    prefix="",
    dim=[1, 2],
    index=None,
    dir="GeneExp",
    cmap=BGY_CMAP,
    norm=None,
    w=4,
    h=4,
    marker_size=30,
    alpha=ALPHA,
    linewidth=EDGE_WIDTH,
    edgecolors="none",
    colorbar=True,
    outline=True,
    method="tsne",
    format="png",
):
    """
    Plot multiple genes on a grid.

    Parameters
    ----------
    data : Pandas dataframe
        Genes x samples expression matrix
    tsne : Pandas dataframe
        Cells x tsne tsne data. Columns should be labeled 'TSNE-1', 'TSNE-2' etc
    genes : array
        List of gene names
    """

    if dir[-1] == "/":
        dir = dir[:-1]

    if not os.path.exists(dir):
        os.mkdir(dir)

    if index is None:
        index = data.index

    if isinstance(genes, pd.core.frame.DataFrame):
        genes = genes["Genes"].values

    if norm is None:
        norm = matplotlib.colors.Normalize(vmin=-3, vmax=3, clip=True)

    # cmap = plt.cm.plasma

    ids, gene_names = get_gene_names(data)

    print(ids, gene_names, genes)

    gene_ids = get_gene_ids(data, genes, ids=ids, gene_names=gene_names)

    print(gene_ids)

    for i in range(0, len(gene_ids)):
        gene_id = gene_ids[i][1]
        gene = gene_ids[i][2]

        print(gene_id, gene)

        exp = get_gene_data(data, gene_id, ids=ids, gene_names=gene_names)

        # fig, ax = libplot.new_fig()

        # expr_plot(tsne, exp, ax=ax)

        # libplot.add_colorbar(fig, cmap)

        fig, ax = expr_plot(
            tsne,
            exp,
            cmap=cmap,
            dim=dim,
            w=w,
            h=h,
            marker_size=marker_size,
            colorbar=colorbar,
            norm=norm,
            alpha=alpha,
            linewidth=linewidth,
            edgecolors=edgecolors,
        )

        if gene_id != gene:
            out = "{}/{}_expr_{}_{}.{}".format(dir, method, gene, gene_id, format)
        else:
            out = "{}/{}_expr_{}.{}".format(dir, method, gene, format)

        savefig(fig, out, pad=0)

        if outline:
            savefig(fig, "tmp.png", pad=0)

            im1 = Image.open("tmp.png")

            # Edge detect on what is left (the clusters)
            imageWithEdges = im1.filter(ImageFilter.FIND_EDGES)
            im_data = np.array(imageWithEdges.convert("RGBA"))

            # r = data[:, :, 0]
            # g = data[:, :, 1]
            # b = data[:, :, 2]
            a = im_data[:, :, 3]

            # (r < 255) | (g < 255) | (b < 255) #(r > 0) & (r == g) & (r == b) & (g == b)
            black_areas = a > 0

            d = im_data[np.where(black_areas)]
            d[:, 0:3] = [64, 64, 64]
            im_data[np.where(black_areas)] = d

            im2 = Image.fromarray(im_data)
            im2.save("edges.png", "png")

            # overlay edges on top of original image to highlight cluster
            # enable if edges desired
            im1.paste(im2, (0, 0), im2)
            im1.save(out, "png")

        plt.close(fig)
