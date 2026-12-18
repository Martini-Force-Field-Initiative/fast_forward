
'''
Functions for plotting fitted interaction distributions
'''

import matplotlib.pyplot as plt
import numpy as np
import pickle
from .interaction_types import INTERACTIONS
from collections import defaultdict

def x_label(inter_type: str) -> str:
    """
    Axis label of the values of ``inter_type``, e.g. ``'Distance [Å]'``, from its
    ``label`` and ``unit`` in :data:`INTERACTIONS`; empty for unknown types.
    """
    spec = INTERACTIONS.get(inter_type, {})
    if 'label' not in spec:
        return ''
    return f"{spec['label']} [{spec['unit']}]"

#: margin around the zoomed region of a distribution plot, as a fraction of its width
ZOOM_MARGIN = 0.05

def _plotter(data: dict, title: str, inter_type: str, ax, y_lower_threshold: float = 0.01, show_legend: bool = True):
    """
    Plot distribution curves.

    If ``y_lower_threshold`` is bigger than 0, the plot zooms in on the region where any
    curve exceeds that fraction of its maximum, with a margin of :data:`ZOOM_MARGIN` of
    its width (at least one bin, at most up to the bins) on either side; otherwise it shows
    the full range of ``x``.

    Parameters
    ----------
    data : dict
        Must include a key ``"x"`` for the shared x-axis values; all other keys are
        curves (e.g. ``"Reference"``, ``"Simulated"``) of the same length.
    title : str
        title of the plot
    inter_type : str
        interaction type, a key of :data:`INTERACTIONS` (x label)
    ax : :class:`matplotlib.axes._axes.Axes`
        axes to plot on
    y_lower_threshold : float, optional
        fraction of each curve's maximum above which it is considered for the zoom (default 0.01)
    show_legend : bool, optional
        whether to draw a legend (default True)
    """
    cols = ['#6970E0', '#E06B69']
    needed_keys = [key for key in list(data.keys()) if key != 'x']
    x_min, x_max = np.inf, -np.inf
    for idx, key in enumerate(needed_keys):
        ax.plot(data['x'],
                data[key],
                c=cols[idx],
                label=key)
        if y_lower_threshold > 0:
            threshold = np.max(data[key]) * y_lower_threshold
            significant_indices = np.where(data[key] > threshold)[0]
            if significant_indices.size > 0: # Only update if we found significant data
                x_min = np.min([x_min, data['x'][np.min(significant_indices)]])
                x_max = np.max([x_max, data['x'][np.max(significant_indices)]])
    bin_width = data['x'][1] - data['x'][0] if len(data['x']) > 1 else 0
    # the outer edges of the bins
    x_low, x_high = data['x'][0] - bin_width / 2, data['x'][-1] + bin_width / 2
    if x_min <= x_max:
        # relative to the shown range, so it looks the same in Å, ° and nm²
        x_pad = max(ZOOM_MARGIN * (x_max - x_min), bin_width)
        # but not beyond the bins, e.g. past +-180° for dihedrals
        ax.set_xlim(max(x_min - x_pad, x_low), min(x_max + x_pad, x_high))
    else: # no zoom, or nothing significant to zoom to
        ax.set_xlim(x_low, x_high)

    if show_legend:
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(x_label(inter_type))


def make_distribution_plot(plot_data: defaultdict, save_plot_data: bool = None, axarr: np.ndarray = None,
                           name: str = 'distribution_plots', data_name: str = 'plot_data.p'):
    '''

    Parameters
    ----------
    plot_data: dict
        Dictionary containing reference and simulated/fitted parameters for interactions, distances or sasa.
        Nested as {interaction_type: {group_name: {'x': x_values, 'Reference': distribution, 'Simulated/Fitted': distribution}}
    axarr: :class:`matplotlib.axes._axes.Axes`
        array of axes to plot the fitted distributions on
    save_plot_data: bool
        if True, save the underlying data for plots as a pickle file
    name: str
        name of the output file (default: distribution_plots)
    data_name: str
        name of the pickle file written with save_plot_data (default: plot_data.p)
    '''

    total_interactions = sum([len(plot_data[i]) for i in plot_data.keys()])

    if not axarr:
        ncols = 5
        nrows = -(total_interactions // -5) # upside-down floor division
        if nrows == 0:
            print("No interactions to plot!")
            return
        fig, axarr = plt.subplots(nrows=nrows, ncols=ncols,
                               figsize=(ncols*4, nrows*4))

    count = 0
    for interaction_type in plot_data.keys():
        # dihedrals are periodic: show the full range instead of zooming in
        y_lower_threshold = 0 if interaction_type == 'dihedrals' else 0.01
        for atom_list in plot_data[interaction_type].keys():
            _plotter(plot_data[interaction_type][atom_list], f'{atom_list} {interaction_type}', interaction_type,
                     axarr.flatten()[count], y_lower_threshold=y_lower_threshold)
            count += 1

    # set ylabel
    if len(axarr.shape) == 2:
        for ax in axarr[:,0]:
            ax.set_ylabel('Probability Density')
    else:
        axarr[0].set_ylabel('Probability Density')

    if save_plot_data:
        with open(data_name, 'wb') as data_file:
            pickle.dump(plot_data, data_file)

    # remove unused axes
    for ax in axarr.flatten()[count:]:
        fig.delaxes(ax)

    # need to make room for the title
    fig.subplots_adjust(hspace = 0.3)

    fig.savefig(f'{name}.png', bbox_inches='tight')

def make_matrix_plot(matrix: np.ndarray, atom_names: list, axarr: np.ndarray = None, name: str = 'score_matrix'):
    '''

    Parameters
    ----------
    matrix: :class:`~numpy.ndarray`
        Quatratic 2D array representing the matrix
    atom_names: list
        List of atom names corresponding to the rows and columns of the matrix
    axarr: :class:`matplotlib.axes._axes.Axes`
        array of axes to plot the fitted distributions on
    name: str
        name of the output file (default: distribution_plots)
    '''
    if not axarr:
        nrows = 1
        ncols = 1
        fig, axarr = plt.subplots(nrows=nrows, ncols=ncols,
                               figsize=(ncols*5+1, nrows*5))
    cax = axarr.imshow(matrix, cmap='coolwarm', vmin=0, vmax=1)
    axarr.set_xticks(np.arange(len(atom_names)), labels=atom_names)
    axarr.set_yticks(np.arange(len(atom_names)), labels=atom_names)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = axarr.text(j, i, f'{matrix[i, j]:.2f}',
                        ha="center", va="center", color="w", fontsize=8)
    cbar = plt.colorbar(cax)
    cbar.set_label('Score', rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=10)
    axarr.set_title('Distance Score Matrix')

    # need to make room for the title
    fig.subplots_adjust(hspace = 0.3)

    fig.savefig(f'{name}.png', bbox_inches='tight')

def make_distances_distribution_plot(plot_data: defaultdict, atom_names: list, save_plot_data: bool = False,
                                     axarr: np.ndarray = None, name: str = 'distance_distribution_plots'):
    '''

    Parameters
    ----------
    matrix: :class:`~numpy.ndarray`
        Quatratic 2D array representing the matrix
    atom_names: list
        List of atom names corresponding to the rows and columns of the matrix
    axarr: :class:`matplotlib.axes._axes.Axes`
        array of axes to plot the fitted distributions on
    name: str
        name of the output file (default: distribution_plots)
    '''

    natoms = len(atom_names)
    if natoms < 2:
        print("Need at least two atoms to plot distance distributions!")
        return
    if not axarr:
        # squeeze=False keeps axarr 2-D even for a single pair (2 atoms -> 1x1 grid)
        fig, axarr = plt.subplots(natoms-1, natoms-1, figsize=(max(natoms*2, 6), max(natoms, 3)),
                                  gridspec_kw={'wspace':0.05,'hspace':0.4}, squeeze=False)

    parsed_names = [name.split("_") for name in atom_names]
    for i in range(natoms-1):
        resid1, name1 = parsed_names[i]
        for j in range(1,natoms):
            resid2, name2 = parsed_names[j]
            ax = axarr[i, j-1]
            if i < j: # plot only upper triangle of the matrix
                atoms_key = f'{resid1}_{name1}_{resid2}_{name2}'
                if atoms_key in plot_data['distances']:
                    _plotter(plot_data['distances'][atoms_key], title='', inter_type='distances', ax=ax,
                             show_legend=False)
                    # compact matrix panels: no y ticks, x label only on the diagonal (below)
                    ax.yaxis.set_ticks([])
                    ax.set_xlabel('')
            else:
                fig.delaxes(ax) # remove lower triangle of the matrix
    
    # add labels to the axes
    for i in range(natoms-1):
        axarr[0, i].set_title(atom_names[i+1], fontsize=14)
        axarr[i, i].set_ylabel(atom_names[i], fontsize=14)
        axarr[i, i].set_xlabel(x_label('distances'))

    # add legend next to last plot
    axarr[natoms-2, natoms-2].legend(loc='upper left', fontsize=10, bbox_to_anchor=(-1, 0.75), frameon=False)
    
    fig.suptitle('Distance Distribution Plots', fontsize=16, y=1.02)

    if save_plot_data:
        with open('plot_data_distribution.p', 'wb') as data_file:
            pickle.dump(plot_data, data_file)

    fig.savefig(f'{name}.png', bbox_inches='tight')