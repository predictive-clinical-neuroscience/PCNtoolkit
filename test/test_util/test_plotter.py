import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from pcntoolkit.util.plotter import _plot_centiles_advanced, _plot_qq
from test.fixtures.plotter_fixtures import create_test_data_with_z

# Use non-interactive backend so no display is needed.
matplotlib.use("Agg")


def test_001_plot_qq_two_figures_in_subplot():
    """_plot_qq should return the parent Figure when an ax is supplied."""
    # Arrange: one shared figure with two side-by-side axes.
    data = create_test_data_with_z()
    fig, (ax_left, ax_right) = plt.subplots(1, 2)

    # Act: draw QQ plots into the two separate axes.
    returned_fig_left = _plot_qq(
        data,
        response_var="metric",
        plt_kwargs={},
        ax=ax_left,
    )
    returned_fig_right = _plot_qq(
        data,
        response_var="metric",
        plt_kwargs={},
        ax=ax_right,
    )

    # Assert: both calls must return the same parent figure.
    assert returned_fig_left is fig
    assert returned_fig_right is fig

    plt.close(fig)


def test_002_plot_qq_should_reflectNewXLabel_when_setAfterReturn():
    """Axes xlabel can be changed after _plot_qq returns."""
    # Arrange
    data = create_test_data_with_z()
    fig, (ax_left, _ax_right) = plt.subplots(1, 2)

    # Act: inject the left axes and then rename its x-label.
    _plot_qq(data, response_var="metric", plt_kwargs={}, ax=ax_left)
    ax_left.set_xlabel("custom x label")

    # Assert: the label update is reflected on the axes object.
    assert ax_left.get_xlabel() == "custom x label"

    plt.close(fig)


def test_003_plot_qq_should_reflectNewYLabel_when_setAfterReturn():
    """Axes ylabel can be changed after _plot_qq returns."""
    # Arrange
    data = create_test_data_with_z()
    fig, (_ax_left, ax_right) = plt.subplots(1, 2)

    # Act: inject the right axes and then rename its y-label.
    _plot_qq(data, response_var="metric", plt_kwargs={}, ax=ax_right)
    ax_right.set_ylabel("custom y label")

    # Assert
    assert ax_right.get_ylabel() == "custom y label"

    plt.close(fig)


def test_004_plot_qq_should_reflectNewTitle_when_setAfterReturn():
    """Axes title can be changed on both subplot axes after _plot_qq returns."""
    # Arrange
    data = create_test_data_with_z()
    fig, (ax_left, ax_right) = plt.subplots(1, 2)

    # Act: draw into both axes, then override titles.
    _plot_qq(data, response_var="metric", plt_kwargs={}, ax=ax_left)
    _plot_qq(data, response_var="metric", plt_kwargs={}, ax=ax_right)
    ax_left.set_title("left panel")
    ax_right.set_title("right panel")

    # Assert: each axes carries its own title.
    assert ax_left.get_title() == "left panel"
    assert ax_right.get_title() == "right panel"

    plt.close(fig)




@pytest.mark.parametrize(
    "show_other,show_legend,selected,expected",
    [
        (True, True, ["A"], True),
        (False, True, ["A"], False),
        (True, False, ["A"], False),
        (True, True, ["A", "B"], False),
        (True, True, [], True),
    ],
)
def test_other_data_legend(
    show_other: bool, show_legend: bool, selected: list[str], expected: bool
) -> None:
    """Only a visible, nonempty other-data layer gets a legend entry."""
    data = create_test_data_with_z()
    grid = data.copy(deep=True)
    grid["centiles"] = xr.DataArray(
        np.zeros((len(grid.observations), 1, 1)),
        dims=("observations", "response_vars", "centile"),
        coords={
            "observations": grid.observations,
            "response_vars": grid.response_vars,
            "centile": [0.5],
        },
    )
    fig = _plot_centiles_advanced(
        grid,
        response_var="metric",
        covariate="age",
        batch_effects={"site": selected},
        scatter_data=data,
        harmonize_data=False,
        show_other_data=show_other,
        show_legend=show_legend,
        show_centile_labels=False,
    )
    legend = fig.axes[0].get_legend()
    labels = [text.get_text() for text in legend.get_texts()] if legend else []
    assert labels.count("Other data") == int(expected)
    if not show_legend:
        assert legend is None
    plt.close(fig)
