"""Characterization tests for PlotController. These pin PlotController's
CURRENT observable behavior — rendering data flow, axis scaling, cutoff
masking, the wConf/wTab/cutoff-popup widget effects — before the step-1
inversion."""

import importlib
import logging
import os
import sys
import threading
import types

import matplotlib
matplotlib.use("Agg", force=True)
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../gui'))
sys.path.insert(0, os.path.dirname(__file__))

import qt_stubs


_AFFECTED_MODULES = (
    "PyQt5", "PyQt5.QtCore", "PyQt5.QtWidgets",
    "CPyConverter", "httplib2",
    "services.plot_controller",
)


@pytest.fixture(scope="module")
def pc_mod():
    saved = {name: sys.modules.get(name) for name in _AFFECTED_MODULES}
    installed = qt_stubs.install_missing_runtime_stubs()
    if installed:
        sys.modules.pop("services.plot_controller", None)
    module = importlib.import_module("services.plot_controller")
    yield module
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class FakeAction:
    def __init__(self):
        self.triggered = qt_stubs.BoundStubSignal()
        self.checked = False

    def setChecked(self, checked):
        self.checked = checked


class FakePlotWidget:
    """The per-tab plot widget: REAL matplotlib figure + fake Qt controls."""

    def __init__(self, nrows=1, ncols=1):
        self.figure = Figure()
        FigureCanvasAgg(self.figure)
        for i in range(nrows * ncols):
            self.figure.add_subplot(nrows, ncols, i + 1)
        self.canvas = self.figure.canvas
        self.histo_autoscale = qt_stubs.FakeCheckBox()
        self.logButton = qt_stubs.FakeButton()
        self.customZoomButton = qt_stubs.FakeButton()
        self.zoom_action = FakeAction()
        self.isEnlarged = False
        self.isLoaded = False
        self.isSelected = False
        self.zoomPress = False
        self.selected_plot_index = None
        self.next_plot_index = -1
        self.rec = None
        self.recDashed = None


class Rig:
    """Composition-root double: wires PlotController exactly as MainWindow does."""

    def __init__(self, module, monkeypatch, nrows=1, ncols=1):
        from services.spectrum_store import SpectrumStore
        self.mod = module
        self.store = SpectrumStore()
        self.cp = FakePlotWidget(nrows, ncols)
        self.geo = {}
        self.info = {}
        self.enlarged = object()          # not-None: skip colorbar creation
        self.auto_index_val = 0
        self.next_index_val = 0
        self.draw_gate_calls = []
        self.clean_popup_calls = []
        self.bind_calls = []
        self.auto_update_calls = []
        self.stop_auto = threading.Event()
        self.msgbox = qt_stubs.fresh_message_box()
        monkeypatch.setattr(module, "QMessageBox", self.msgbox)

        self.view_state = types.SimpleNamespace(
            getGeo=lambda: self.geo,
            setGeo=self.geo.__setitem__,
            getSpectrumViewInfo=self.get_info,
            setSpectrumViewInfo=self.set_info,
            getSpectrumViewDict=lambda: self.info,
            nameFromIndex=lambda i: self.geo.get(i),
            getEnlargedSpectrum=lambda: self.enlarged,
        )
        self.pc = module.PlotController(
            spectra=self.store,
            get_current_plot=lambda: self.cp,
            view_state=self.view_state,
            auto_index=lambda: self.auto_index_val,
            next_index=lambda: self.next_index_val,
            bind_dynamic_signal=lambda: self.bind_calls.append(1),
            draw_gate=self.draw_gate_calls.append,
            clean_popup_exit=self.clean_popup_calls.append,
            auto_update_start=lambda: self.auto_update_calls.append(1),
            stop_auto_update_thread=self.stop_auto,
            min_y=0.001, max_y=1024, min_z=0.001, max_z=256,
            parent_widget=None,
            logger=logging.getLogger("test.plot_controller"),
        )
        # output signals, recorded from construction on
        self.prepared = qt_stubs.record_signal(self.pc.cutoffPopupPrepared)
        self.close_req = qt_stubs.record_signal(self.pc.cutoffPopupCloseRequested)

    def get_info(self, key, index=None):
        return self.info.get(index, {}).get(key)

    def set_info(self, index=None, **kwargs):
        self.info.setdefault(index, {}).update(kwargs)

    def add_1d(self, name="h1", index=0, binx=10, minx=0.0, maxx=10.0, data=None):
        if data is None:
            data = np.arange(binx + 1, dtype=float)
        self.store.set(name, dim=1, binx=binx, minx=minx, maxx=maxx,
                       data=data, parameters=[], type="1")
        self.geo[index] = name
        ax = self.cp.figure.axes[index]
        self.info.setdefault(index, {}).update(axis=ax, name=name)
        return ax


@pytest.fixture
def rig(pc_mod, monkeypatch):
    return Rig(pc_mod, monkeypatch)


# ---------------------------------------------------------------- pure logic

def test_custom_min_max_semantics(rig):
    # pin: min/max over strictly positive values only
    assert rig.pc.customMinMax(np.array([0, 3, 1, 7])) == (1, 7)
    assert rig.pc.customMinMax(np.zeros(4)) == (None, None)
    masked = np.ma.masked_where(np.array([5, 1, 9]) > 6, np.array([5, 1, 9]))
    assert rig.pc.customMinMax(masked) == (1, 5)


def test_create_range(pc_mod):
    r = pc_mod.PlotController.createRange(4, 0, 8)
    assert list(r) == [0.0, 2.0, 4.0, 6.0, 8.0]


def test_cutoff_masked_data(rig):
    rig.add_1d(data=np.array([0.0, 2.0, 5.0, 9.0]), binx=3)
    rig.set_info(index=0, cutoff=[3.0, 8.0])
    w = rig.pc._cutoff_masked_data(0)
    assert list(w.compressed()) == [5.0]
    # canonical store data untouched
    assert list(rig.store.get("h1", "data")) == [0.0, 2.0, 5.0, 9.0]


def test_get_min_max_in_range_1d(rig):
    rig.add_1d(binx=10, minx=0.0, maxx=10.0, data=np.arange(11, dtype=float))
    # bins for x in (2, 8]: data[3:10].max() * 1.1
    assert rig.pc.getMinMaxInRange(0, xmin=2.0, xmax=8.0) == pytest.approx(9 * 1.1)


def test_get_axis_properties(rig):
    ax = rig.add_1d()
    ax.set_xlim(1, 9)
    ax.set_ylim(2, 8)
    xr, yr = rig.pc.getAxisProperties(0)
    assert xr == [1.0, 9.0] and yr == [2.0, 8.0]


# ------------------------------------------------------------- axis scaling

def test_set_axis_scale_1d_linear_and_log(rig):
    ax = rig.add_1d()
    rig.set_info(index=0, minx=0.0, maxx=10.0, miny=1.0, maxy=100.0, log=False)
    rig.pc.setAxisScale(ax, 0, "x", "y")
    assert ax.get_xlim() == (0.0, 10.0)
    assert ax.get_ylim() == (1.0, 100.0)
    assert ax.get_yscale() == "linear"

    rig.set_info(index=0, log=True)
    rig.pc.setAxisScale(ax, 0, "log")
    assert ax.get_yscale() == "log"
    # miny/maxy written back to the display tier
    assert rig.get_info("miny", index=0) == 1.0
    assert rig.get_info("maxy", index=0) == 100.0


def test_set_axis_scale_log_with_miny_none_does_not_crash(rig):
    # Regression: the log branch did `if ymin <= 0` where ymin could be None
    # when only miny (not maxy) was unset — the both-empty fallback on line 99
    # doesn't fire in the asymmetric case, so `None <= 0` raised TypeError.
    # The asymmetric-None guard coerces ymin to the log-safe default self.minY.
    ax = rig.add_1d()
    rig.cp.histo_autoscale.setChecked(False)
    # maxy is a real value but miny is left UNSET -> get_info("miny") is None
    rig.set_info(index=0, minx=0.0, maxx=10.0, maxy=100.0, log=True)
    rig.pc.setAxisScale(ax, 0, "log")            # must not raise TypeError
    assert ax.get_yscale() == "log"
    lo, hi = ax.get_ylim()
    assert lo == pytest.approx(0.001)            # coerced to self.minY
    assert hi == pytest.approx(100.0)


def test_set_axis_scale_1d_autoscale_uses_visible_range(rig):
    ax = rig.add_1d(binx=10, minx=0.0, maxx=10.0, data=np.arange(11, dtype=float))
    rig.set_info(index=0, minx=2.0, maxx=8.0, miny=0.0, maxy=0.0, log=False)
    rig.cp.histo_autoscale.setChecked(True)
    rig.pc.setAxisScale(ax, 0, "x", "y")
    # ymax recomputed from the data inside the visible x-range
    assert ax.get_ylim()[1] == pytest.approx(9 * 1.1)


def test_set_axis_scale_skips_pad_the_store_no_longer_knows(rig):
    # Regression: the dimension test was `if dim == 1: ... else: <2D path>`,
    # so a pad whose name the store cannot resolve (dim None) took the 2D
    # branch and called set_clim on the per-tab slot's artist.
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line, minz=0.0, maxz=100.0, log=True)
    before = (ax.get_xlim(), ax.get_ylim(), ax.get_yscale())

    rig.geo[0] = "empty"                         # what InitializeCanvas leaves behind
    rig.pc.setAxisScale(ax, 0, "log")            # must not raise AttributeError
    assert (ax.get_xlim(), ax.get_ylim(), ax.get_yscale()) == before

    del rig.geo[0]                               # index past the new, smaller grid
    rig.pc.setAxisScale(ax, 0, "log")
    assert (ax.get_xlim(), ax.get_ylim(), ax.get_yscale()) == before


# ---------------------------------------------------------------- rendering

def make_line(ax):
    line, = ax.plot([], [], drawstyle='steps')
    return line


def test_plot_plot_1d_sets_bin_edges_from_store(rig):
    ax = rig.add_1d(binx=10, minx=0.0, maxx=10.0)
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc.plotPlot(0)
    x, y = line.get_data()
    assert len(x) == 11 and x[0] == 0.0 and x[-1] == 10.0
    assert list(y) == list(np.arange(11, dtype=float))


def test_setup_plot_1d_uses_rest_tier_bin_edges(rig):
    # pin: view tier (per-tab minx/maxx) holds a ZOOM range; bin edges must
    # come from the store tier or the spectrum compresses into the zoom window.
    ax = rig.add_1d(binx=10, minx=0.0, maxx=10.0)
    rig.set_info(index=0, minx=4.0, maxx=6.0)      # zoomed view range
    rig.pc.setupPlot(ax, 0)
    line = rig.get_info("spectrum", index=0)
    x = line.get_xdata()
    assert x[0] == 0.0 and x[-1] == 10.0           # store tier, not 4..6
    assert ax.get_xlim() == (4.0, 6.0)             # view restore untouched


def test_setup_plot_2d_imshow_extent_from_store(rig):
    rig.store.set("m2", dim=2, binx=4, minx=0.0, maxx=4.0,
                  biny=4, miny=0.0, maxy=8.0,
                  data=np.arange(16, dtype=float).reshape(4, 4),
                  parameters=[], type="2")
    rig.geo[0] = "m2"
    ax = rig.cp.figure.axes[0]
    rig.info.setdefault(0, {}).update(axis=ax, name="m2",
                                      minx=0.0, maxx=4.0, binx=4, biny=4)
    rig.pc.setupPlot(ax, 0)
    spectrum = rig.get_info("spectrum", index=0)
    assert list(spectrum.get_extent()) == [0.0, 4.0, 0.0, 8.0]


def add_2d(rig, name="m2", index=0, n=4, data=None):
    if data is None:
        data = np.arange(n * n, dtype=np.int32).reshape(n, n)
    rig.store.set(name, dim=2, binx=n, minx=0.0, maxx=float(n),
                  biny=n, miny=0.0, maxy=float(n), data=data,
                  parameters=[], type="2")
    rig.geo[index] = name
    ax = rig.cp.figure.axes[index]
    rig.info.setdefault(index, {}).update(axis=ax, name=name, minx=0.0, maxx=float(n),
                                          miny=0.0, maxy=float(n), binx=n, biny=n)
    rig.pc.setupPlot(ax, index)
    return rig.get_info("spectrum", index=index)


def test_setup_plot_2d_resamples_before_colour_mapping(rig):
    # the render-tick win: matplotlib must downsample the counts to screen
    # pixels first, not colour-map the full array and then throw pixels away
    spectrum = add_2d(rig)
    assert spectrum.get_interpolation_stage() == "data"


def test_plot_plot_2d_artist_owns_a_copy_and_masks_zeros(rig):
    # plotPlot hands the artist a masked view of the live shm array and relies
    # on set_data copying it; the store array must never be what the artist holds
    data = np.array([[0, 3], [5, 0]], dtype=np.int32)
    spectrum = add_2d(rig, n=2, data=data)
    rig.pc.plotPlot(0)
    held = spectrum.get_array()
    assert not np.shares_memory(np.ma.getdata(held), rig.store.get("m2", "data"))
    assert np.ma.getmaskarray(held).tolist() == [[True, False], [False, True]]
    assert np.ma.getdata(held).tolist() == data.tolist()


def test_update_plot_grid_flow(rig):
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc._layout_dirty = False
    rig.pc.updatePlot()
    assert rig.clean_popup_calls == [False]
    assert rig.draw_gate_calls == [0]
    x, _ = line.get_data()
    assert len(x) == 11                             # plotPlot ran


def test_update_plot_no_axis_never_pops_modal(rig):
    # regression: an auto-update tick that finds a geometry slot with
    # no built axis (polling started before Add/geometry, or a config change)
    # must NOT raise a modal dialog — the timer keeps firing, so a modal here
    # stacks a new blocking dialog every tick and freezes the GUI.
    rig.geo[0] = "h1"          # geometry references a spectrum...
    assert rig.info == {}      # ...but no axis has been built for it
    rig.pc.updatePlot()
    assert rig.msgbox.calls == []          # no dialog from the render tick
    assert rig.draw_gate_calls == []       # nothing drawn, cleanly skipped


def test_update_plot_skips_empty_slot_but_draws_valid_one(pc_mod, monkeypatch):
    # A half-configured grid (slot 0 unbuilt, slot 1 valid) must still refresh
    # the valid pad instead of bailing on the whole tick.
    rig = Rig(pc_mod, monkeypatch, nrows=1, ncols=2)
    rig.geo[0] = "missing"
    ax = rig.add_1d(name="h1", index=1)
    line = make_line(ax)
    rig.set_info(index=1, spectrum=line)
    rig.pc._layout_dirty = False
    rig.pc.updatePlot()
    assert rig.msgbox.calls == []
    assert rig.draw_gate_calls == [1]      # valid slot 1 was drawn


def test_zoom_in_out_1d(rig):
    ax = rig.add_1d()
    line = make_line(ax)
    ax.set_ylim(0.0, 100.0)
    rig.set_info(index=0, spectrum=line)
    rig.cp.histo_autoscale.setChecked(True)
    rig.pc.zoomInOut("in")
    assert ax.get_ylim() == (0.0, 50.0)
    assert rig.cp.histo_autoscale.isChecked() is False
    assert rig.draw_gate_calls == [0]
    rig.pc.zoomInOut("out")
    assert ax.get_ylim() == (0.0, 100.0)


def test_zoom_in_out_takes_the_pad_it_is_given(pc_mod, monkeypatch):
    """ctrl+wheel acts on the pad under the cursor, which need not be the
    selected one the buttons use."""
    rig = Rig(pc_mod, monkeypatch, nrows=1, ncols=2)
    rig.add_1d(name="h0", index=0)
    ax = rig.add_1d(name="h1", index=1)
    line = make_line(ax)
    ax.set_ylim(0.0, 100.0)
    rig.set_info(index=1, spectrum=line)
    rig.pc.zoomInOut("in", 1)
    assert ax.get_ylim() == (0.0, 50.0)
    assert rig.draw_gate_calls == [1]
    rig.pc.zoomInOut("out", 1)
    assert ax.get_ylim() == (0.0, 100.0)


def test_log_button_toggles_scale(rig):
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line, minx=0.0, maxx=10.0,
                 miny=1.0, maxy=100.0, log=False)
    rig.pc.logButtonCallback(0)
    assert rig.get_info("log", index=0) is True
    assert ax.get_yscale() == "log"
    rig.pc.logButtonCallback(0)
    assert rig.get_info("log", index=0) is False
    assert ax.get_yscale() == "linear"


# --------------------------------------------- layout / add-plot arguments

def test_mark_geometry_applied(rig):
    assert rig.pc.geometry_applied is False
    rig.pc.markGeometryApplied()
    assert rig.pc.geometry_applied is True


def test_plot_position_walks_given_layout(rig):
    assert rig.pc.plotPosition(0, [2, 2]) == (0, 0)
    assert rig.pc.plotPosition(1, [2, 2]) == (0, 1)
    assert rig.pc.plotPosition(3, [2, 2]) == (1, 1)


def test_add_plot_requires_geometry(rig):
    rig.pc.geometry_applied = False
    rig.pc.addPlot("h1")
    assert rig.geo == {} and rig.msgbox.calls == []


def test_add_plot_warns_when_no_spectra_connected(rig):
    rig.pc.geometry_applied = True
    rig.pc.addPlot(None)                           # empty histo_list
    assert rig.msgbox.calls[0][0] == "about"
    assert any("Connection" in text for _, _, text in rig.msgbox.calls)


def test_add_plot_places_selected_spectrum(rig):
    rig.pc.geometry_applied = True
    rig.store.set("h1", dim=1, binx=10, minx=0.0, maxx=10.0,
                  data=np.arange(11, dtype=float), parameters=[], type="1")
    ax = rig.cp.figure.axes[0]
    rig.info.setdefault(0, {}).update(axis=ax, name="h1", miny=0.0)
    rig.pc.addPlot("h1", tab_click_bound=True)
    assert rig.geo == {0: "h1"}
    assert rig.cp.histo_autoscale.isChecked() is True
    assert rig.cp.logButton.down is False
    assert rig.get_info("log", index=0) is False
    assert 0 in rig.draw_gate_calls
    assert rig.cp.recDashed is not None
    assert rig.cp.isSelected is False


# ------------------------------------------------------------- cutoff popup

def test_ok_cutoff_applies_ranges_and_requests_close(rig):
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.cp.selected_plot_index = 0
    rig.pc.okCutoff("8", "2", "1", "50")           # x min/max swapped on purpose
    assert ax.get_xlim() == (2.0, 8.0)             # swapped back
    assert ax.get_ylim() == (1.0, 50.0)
    assert rig.get_info("minx", index=0) == 2.0
    assert rig.get_info("maxx", index=0) == 8.0
    assert rig.draw_gate_calls == [0]
    assert rig.close_req == [()]


def test_ok_cutoff_invalid_input_aborts(rig):
    rig.add_1d()
    rig.cp.selected_plot_index = 0
    rig.set_info(index=0, spectrum=make_line(rig.info[0]["axis"]))
    rig.pc.okCutoff("junk", "2", "1", "50")
    assert rig.close_req == []                     # bails before closing


def test_cutoff_button_publishes_popup_payload(rig):
    ax = rig.add_1d()
    ax.set_xlim(1.0, 9.0)
    ax.set_ylim(2.0, 60.0)
    rig.cp.selected_plot_index = 0
    rig.set_info(index=0, cutoff=[None, None])
    rig.pc.cutoffButtonCallback()
    assert rig.prepared == [({"name": "h1", "dim": 1,
                              "xmin": 1.0, "xmax": 9.0,
                              "ymin": 2.0, "ymax": 60.0,
                              "zmin": None, "zmax": None},)]
    assert rig.cp.histo_autoscale.isChecked() is False


def test_cutoff_button_without_selection_warns(rig):
    rig.cp.selected_plot_index = None
    rig.pc.cutoffButtonCallback()
    assert rig.msgbox.calls[0][0] == "about"
    assert rig.prepared == []


def test_reset_cutoff_clears_and_requests_close(rig):
    rig.add_1d()
    rig.cp.selected_plot_index = 0
    rig.set_info(index=0, cutoff=[3.0, 8.0])
    rig.pc.resetCutoff(doUpdate=False)
    assert rig.get_info("cutoff", index=0) == [None, None]
    assert rig.close_req == [()]


# ------------------------------------------------ change-driven redraw skip

def _spy_draw_idle(rig):
    """Replace the real Agg draw_idle with a call counter."""
    draws = []
    rig.cp.canvas.draw_idle = lambda: draws.append(1)
    return draws


def test_timer_tick_skips_redraw_when_data_unchanged(rig):
    # the auto-update timer tick (_updatePlotOnGui -> updatePlot(force=False))
    # must NOT redraw when no pad's counts changed since the previous tick.
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc._layout_dirty = False
    draws = _spy_draw_idle(rig)

    rig.pc._updatePlotOnGui()                     # first tick: draws + records sig
    assert draws == [1]
    assert rig.draw_gate_calls == [0]

    rig.pc._updatePlotOnGui()                     # data identical: skip entirely
    assert draws == [1]                           # no second draw
    assert rig.draw_gate_calls == [0]             # loop body did not re-run


def test_timer_tick_redraws_when_counts_change(rig):
    # A cumulative-counter increment must move the signature -> redraw.
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc._layout_dirty = False
    draws = _spy_draw_idle(rig)

    rig.pc._updatePlotOnGui()
    assert draws == [1]

    w = rig.store.get("h1", "data")               # live shm view; counts grow
    w[:] = w + 1
    rig.pc._updatePlotOnGui()
    assert draws == [1, 1]                         # changed -> drew again
    assert rig.draw_gate_calls == [0, 0]


def test_forced_updateplot_always_redraws_even_if_unchanged(rig):
    # The hide-gates toggle / gate / sum-region / geometry paths call updatePlot()
    # with force=True (default) and must ALWAYS render, even with static data —
    # otherwise a toggle would not take effect until counts next changed.
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc._layout_dirty = False
    draws = _spy_draw_idle(rig)

    rig.pc._updatePlotOnGui()                      # timer tick records signature
    assert draws == [1]

    rig.pc.updatePlot()                            # force=True, data unchanged
    assert draws == [1, 1]                         # still drew
    rig.pc.updatePlot()
    assert draws == [1, 1, 1]


def test_first_timer_tick_always_draws(rig):
    # No prior signature (None) -> never skip the very first tick.
    ax = rig.add_1d()
    line = make_line(ax)
    rig.set_info(index=0, spectrum=line)
    rig.pc._layout_dirty = False
    draws = _spy_draw_idle(rig)
    assert rig.pc._last_tick_signature is None

    rig.pc._updatePlotOnGui()
    assert draws == [1]
    assert rig.pc._last_tick_signature is not None


def test_add_plot_2d_scans_y_window_from_ylim_not_xlim(pc_mod, monkeypatch):
    # the 2D branch of addPlot read `ymin, ymax = ax.get_xlim()`, so the
    # initial z-autoscale scanned the wrong y-bin window on asymmetric spectra.
    r = Rig(pc_mod, monkeypatch)
    r.store.set("m2", dim=2, binx=10, minx=0.0, maxx=10.0,
                biny=20, miny=0.0, maxy=100.0,
                data=np.ones((20, 10)), parameters=[], type="2")
    # pre-seed the axis (the Rig's set_info doesn't mirror spectrum->axis)
    r.info[0] = {"axis": r.cp.figure.axes[0]}
    calls = []

    def fake_min_max(index, **limits):
        calls.append(limits)
        return (1.0, 2.0)

    monkeypatch.setattr(r.pc, "getMinMaxInRange", fake_min_max)
    r.pc.markGeometryApplied()
    r.pc.addPlot("m2", tab_click_bound=True)

    two_d = [c for c in calls if "ymin" in c][-1]   # the addPlot-branch call
    assert two_d["xmin"] == pytest.approx(0.0)
    assert two_d["xmax"] == pytest.approx(10.0)
    assert two_d["ymin"] == pytest.approx(0.0)
    assert two_d["ymax"] == pytest.approx(100.0)    # pre-fix: 10.0 (the xlim)


def test_ok_cutoff_accepts_decimal_values(rig):
    # cutoff fields were gated by isdigit(), silently dropping "10.5".
    rig.store.set("m2", dim=2, binx=4, minx=0.0, maxx=4.0,
                  biny=4, miny=0.0, maxy=4.0,
                  data=np.ones((4, 4)), parameters=[], type="2")
    rig.geo[0] = "m2"
    ax = rig.cp.figure.axes[0]
    art = ax.imshow(np.ones((4, 4)))
    rig.info[0] = {"axis": ax, "spectrum": art}
    rig.cp.selected_plot_index = 0
    rig.pc.okCutoff("0", "4", "0", "4", "10.5", "200.5")
    assert rig.get_info("cutoff", index=0) == [10.5, 200.5]   # pre-fix: None


def test_reset_all_continues_past_empty_pad(pc_mod, monkeypatch):
    # customHomeButtonCallback returned at the first pad without a
    # spectrum artist, so "Reset all" never reached later pads.
    r = Rig(pc_mod, monkeypatch, nrows=1, ncols=2)
    r.geo[0] = "ghost"                       # pad with no spectrum artist
    ax1 = r.add_1d(name="h1", index=1, binx=4, minx=0.0, maxx=4.0,
                   data=np.arange(5, dtype=float))
    line, = ax1.plot([], [], drawstyle="steps")
    r.set_info(index=1, spectrum=line)
    ax1.set_xlim(1.0, 2.0)                   # zoomed in; reset should restore
    r.pc.customHomeButtonCallback()          # index=None -> all pads
    assert 1 in r.draw_gate_calls            # pre-fix: [] (returned at pad 0)
    assert ax1.get_xlim() == (0.0, 4.0)


def test_set_cmap_norm_log_coerces_zero_zmin(rig):
    # `if zmin and zmin <= 0` let zmin == 0 through -> LogNorm(vmin=0),
    # which matplotlib rejects at draw time.
    ax = rig.cp.figure.axes[0]
    art = ax.imshow(np.ones((4, 4)))
    art.set_clim(0.0, 100.0)
    rig.geo[0] = "m2"
    rig.info[0] = {"axis": ax, "spectrum": art}
    rig.pc.setCmapNorm("log", 0)
    assert art.norm.vmin > 0                 # pre-fix: 0.0
    assert art.norm.vmax == pytest.approx(100.0)


# ------------------------------------------------- per-pad dirty redraw (PERF_2 #3)

def _two_pad_rig(pc_mod, monkeypatch):
    """Two 1-D pads, both primed with a drawn frame. Returns (rig, replotted)
    where `replotted` records which pad indices plotPlot touched."""
    r = Rig(pc_mod, monkeypatch, nrows=1, ncols=2)
    for index, name in ((0, 'h1'), (1, 'h2')):
        ax = r.add_1d(name=name, index=index)
        r.set_info(index=index, spectrum=make_line(ax))
    r.pc._layout_dirty = False
    replotted = []
    original = r.pc.plotPlot
    monkeypatch.setattr(r.pc, 'plotPlot',
                        lambda index, cmap=None: (replotted.append(index),
                                                  original(index, cmap))[1])
    return r, replotted


def test_unchanged_pad_is_not_replotted_on_a_timer_tick(pc_mod, monkeypatch):
    """The point of the per-pad skip: one live spectrum must not cost a
    re-mask + set_data on every idle pad beside it."""
    r, replotted = _two_pad_rig(pc_mod, monkeypatch)
    r.pc._updatePlotOnGui()                       # first tick draws both
    assert sorted(replotted) == [0, 1]
    replotted.clear()

    w = r.store.get('h1', 'data')                 # only pad 0's counts move
    w[:] = w + 1
    r.pc._updatePlotOnGui()
    assert replotted == [0], "the idle pad was replotted anyway"


def test_changed_pad_is_still_replotted(pc_mod, monkeypatch):
    r, replotted = _two_pad_rig(pc_mod, monkeypatch)
    r.pc._updatePlotOnGui()
    replotted.clear()
    w = r.store.get('h2', 'data')                 # the OTHER pad this time
    w[:] = w + 1
    r.pc._updatePlotOnGui()
    assert replotted == [1]


def test_forced_updateplot_replots_every_pad(pc_mod, monkeypatch):
    """A forced call is how a log/cutoff/gate/colormap change reaches the pads;
    it must never consult the per-pad cache."""
    r, replotted = _two_pad_rig(pc_mod, monkeypatch)
    r.pc._updatePlotOnGui()
    replotted.clear()
    r.pc.updatePlot()                             # force=True, nothing changed
    assert sorted(replotted) == [0, 1]


def test_first_tick_replots_every_pad(pc_mod, monkeypatch):
    r, replotted = _two_pad_rig(pc_mod, monkeypatch)
    r.pc._updatePlotOnGui()
    assert sorted(replotted) == [0, 1]


def test_pad_fingerprints_of_one_tab_are_not_used_for_another(pc_mod, monkeypatch):
    """Two tabs with the same spectrum on pad 0: the second tab's pad was
    skipped as unchanged against the first tab's last frame, and kept the
    counts from when it was last shown."""
    r = Rig(pc_mod, monkeypatch)
    ax_a = r.add_1d("h1", 0)
    r.set_info(index=0, spectrum=make_line(ax_a))
    tab_a = (r.cp, r.info)
    cp_b = FakePlotWidget()
    ax_b = cp_b.figure.axes[0]
    tab_b = (cp_b, {0: {"axis": ax_b, "name": "h1", "spectrum": make_line(ax_b)}})
    r.pc._layout_dirty = False

    def show(tab):
        r.cp, r.info = tab

    show(tab_b); r.pc._updatePlotOnGui()          # B drawn with the first counts
    show(tab_a); r.pc._updatePlotOnGui()
    w = r.store.get("h1", "data")
    w[:] = w + 5                                  # the run goes on while A is shown
    r.pc._updatePlotOnGui()
    show(tab_b)                                   # the run stopped; back to B
    r.pc._updatePlotOnGui()
    assert list(tab_b[1][0]["spectrum"].get_ydata()) == list(w)


def test_cutoff_change_on_one_pad_replots_only_that_pad(pc_mod, monkeypatch):
    """A cutoff edit changes what the pad renders without touching counts, so
    the per-pad fingerprint has to carry it or the edit would not show."""
    r, replotted = _two_pad_rig(pc_mod, monkeypatch)
    r.pc._updatePlotOnGui()
    replotted.clear()
    r.set_info(index=1, cutoff=[2.0, 5.0])
    r.pc._updatePlotOnGui()
    assert replotted == [1]


def test_home_zeroes_the_y_bottom_for_a_1d_pad(pc_mod, monkeypatch):
    # The store holds no y range for a 1-D spectrum, so Home has to supply the
    # bottom itself; reading None out of the store left set_ylim's lower limit
    # untouched and a y-zoomed pad stayed zoomed after "Reset".
    r = Rig(pc_mod, monkeypatch, nrows=1, ncols=2)
    ax = r.add_1d(name="h1", index=0, binx=4, minx=0.0, maxx=4.0,
                  data=np.arange(5, dtype=float))
    line, = ax.plot([], [], drawstyle="steps")
    r.set_info(index=0, spectrum=line)
    assert r.store.get("h1", "miny") is None
    ax.set_ylim(5.0, 6.0)                    # y-zoomed; Home must undo it

    r.pc.customHomeButtonCallback(index=0)

    assert ax.get_ylim()[0] == 0             # pre-fix: 5.0 (set_ylim(None, ...))
    assert r.get_info("miny", index=0) == 0  # and the display tier agrees


# ---------------------------------------------------------------- wheel scroll on x

def _zoomed(rig, lo=40.0, hi=60.0):
    ax = rig.add_1d(binx=100, minx=0.0, maxx=100.0)
    ax.set_xlim(lo, hi)
    return ax


def test_wheel_down_slides_the_view_toward_higher_x(rig):
    ax = _zoomed(rig)
    assert rig.pc.scrollXAxis(0, -1) is True          # step -1 = one notch down
    assert ax.get_xlim() == pytest.approx((44.0, 64.0))   # a fifth of the 20-wide view
    assert (rig.info[0]["minx"], rig.info[0]["maxx"]) == pytest.approx((44.0, 64.0))


def test_wheel_up_slides_the_view_toward_lower_x(rig):
    ax = _zoomed(rig)
    assert rig.pc.scrollXAxis(0, 1) is True
    assert ax.get_xlim() == pytest.approx((36.0, 56.0))


def test_one_wheel_event_moves_a_fifth_whatever_its_step_size(rig):
    """Seen live: one scroll threw the view to the end. Some platforms report
    the step in pixels (tens or hundreds per event), not notches, so only the
    direction is used."""
    ax = _zoomed(rig)
    rig.pc.scrollXAxis(0, -120.0)
    assert ax.get_xlim() == pytest.approx((44.0, 64.0))
    rig.pc.scrollXAxis(0, 0.25)
    assert ax.get_xlim() == pytest.approx((40.0, 60.0))


def test_wheel_scroll_stops_at_the_ends_and_keeps_the_width(rig):
    ax = _zoomed(rig, 85.0, 99.0)
    rig.pc.scrollXAxis(0, -3)                         # would overshoot the top
    assert ax.get_xlim() == pytest.approx((86.0, 100.0))
    assert rig.pc.scrollXAxis(0, -1) is False         # already there
    ax.set_xlim(1.0, 15.0)
    rig.pc.scrollXAxis(0, 3)
    assert ax.get_xlim() == pytest.approx((0.0, 14.0))


def test_wheel_scroll_does_nothing_when_not_magnified(rig):
    ax = rig.add_1d(binx=100, minx=0.0, maxx=100.0)
    ax.set_xlim(0.0, 100.0)
    assert rig.pc.scrollXAxis(0, -1) is False
    assert ax.get_xlim() == pytest.approx((0.0, 100.0))
    assert "minx" not in rig.info[0]


def test_wheel_scroll_on_a_pad_without_a_spectrum_is_ignored(rig):
    assert rig.pc.scrollXAxis(0, -1) is False


# ---------------------------------------------------------------- wheel zoom on x

def _peaked(rig, lo=0.0, hi=100.0):
    """100 bins over 0..100: flat 10 counts, 50 at x=30, 200 at x=80."""
    data = np.full(101, 10.0)
    data[31] = 50.0
    data[81] = 200.0
    ax = rig.add_1d(binx=100, minx=0.0, maxx=100.0, data=data)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, 220.0)
    return ax


def test_wheel_up_zooms_in_around_the_cursor(rig):
    ax = _peaked(rig, 20.0, 60.0)
    assert rig.pc.scrollZoomX(0, 1, 30.0) is True
    lo, hi = ax.get_xlim()
    assert (lo, hi) == pytest.approx((22.0, 54.0))        # each side x 0.8
    # the cursor's x sits at the same fraction of the view as before
    assert (30.0 - lo) / (hi - lo) == pytest.approx((30.0 - 20.0) / 40.0)
    assert (rig.info[0]["minx"], rig.info[0]["maxx"]) == pytest.approx((22.0, 54.0))


def test_wheel_down_zooms_out_around_the_cursor(rig):
    ax = _peaked(rig, 20.0, 60.0)
    assert rig.pc.scrollZoomX(0, -1, 30.0) is True
    lo, hi = ax.get_xlim()
    assert (lo, hi) == pytest.approx((17.5, 67.5))        # each side / 0.8
    assert (30.0 - lo) / (hi - lo) == pytest.approx(0.25)


def test_wheel_zoom_in_then_out_returns_to_the_same_view(rig):
    ax = _peaked(rig, 20.0, 60.0)
    rig.pc.scrollZoomX(0, 1, 33.0)
    rig.pc.scrollZoomX(0, -1, 33.0)
    assert ax.get_xlim() == pytest.approx((20.0, 60.0))


def test_wheel_zoom_uses_only_the_direction_of_the_step(rig):
    ax = _peaked(rig, 20.0, 60.0)
    rig.pc.scrollZoomX(0, 120.0, 30.0)
    assert ax.get_xlim() == pytest.approx((22.0, 54.0))


def test_wheel_zoom_in_fits_y_to_the_highest_bin_in_view(rig):
    ax = _peaked(rig, 20.0, 60.0)
    rig.pc.scrollZoomX(0, 1, 30.0)                        # 22..54 holds the 50 peak only
    assert ax.get_ylim() == pytest.approx((0.0, 55.0))    # 50 with the usual 10% headroom
    assert (rig.info[0]["miny"], rig.info[0]["maxy"]) == pytest.approx((0.0, 55.0))
    assert rig.draw_gate_calls == [0]                     # 1D gates follow the y-range


def test_wheel_zoom_in_keeps_the_y_bottom(rig):
    ax = _peaked(rig, 20.0, 60.0)
    ax.set_ylim(5.0, 220.0)
    rig.pc.scrollZoomX(0, 1, 30.0)
    assert ax.get_ylim() == pytest.approx((5.0, 55.0))


def test_wheel_zoom_out_fits_y_to_a_taller_peak_coming_into_view(rig):
    """Seen live: zooming in rescaled y but zooming out did not, so a taller
    peak entering the view was cut off."""
    ax = _peaked(rig, 50.0, 78.0)                         # flat 10 counts in view
    ax.set_ylim(0.0, 11.0)
    rig.pc.scrollZoomX(0, -1, 70.0)                       # 45..80 now holds the 200 peak
    assert ax.get_xlim() == pytest.approx((45.0, 80.0))
    assert ax.get_ylim() == pytest.approx((0.0, 220.0))
    assert (rig.info[0]["miny"], rig.info[0]["maxy"]) == pytest.approx((0.0, 220.0))
    assert rig.draw_gate_calls == [0]


def test_wheel_zoom_out_keeps_y_fitted_when_nothing_taller_appears(rig):
    ax = _peaked(rig, 20.0, 60.0)
    ax.set_ylim(0.0, 300.0)
    rig.pc.scrollZoomX(0, -1, 30.0)                       # 17.5..67.5: the 50 peak only
    assert ax.get_ylim() == pytest.approx((0.0, 55.0))


def test_wheel_zoom_out_stops_at_the_full_range(rig):
    ax = _peaked(rig, 2.0, 98.0)
    assert rig.pc.scrollZoomX(0, -1, 50.0) is True
    assert ax.get_xlim() == pytest.approx((0.0, 100.0))
    assert rig.pc.scrollZoomX(0, -1, 50.0) is False       # nothing more to show
    assert ax.get_xlim() == pytest.approx((0.0, 100.0))


def test_wheel_zoom_in_stops_at_one_bin(rig):
    ax = _peaked(rig, 30.0, 31.2)
    assert rig.pc.scrollZoomX(0, 1, 30.5) is False        # 0.96 wide would be under a bin
    assert ax.get_xlim() == pytest.approx((30.0, 31.2))


def test_wheel_zoom_on_a_pad_without_a_spectrum_or_cursor_is_ignored(rig):
    assert rig.pc.scrollZoomX(0, 1, 5.0) is False
    ax = _peaked(rig, 20.0, 60.0)
    assert rig.pc.scrollZoomX(0, 1, None) is False
    assert rig.pc.scrollZoomX(0, 0, 30.0) is False
    assert ax.get_xlim() == pytest.approx((20.0, 60.0))
