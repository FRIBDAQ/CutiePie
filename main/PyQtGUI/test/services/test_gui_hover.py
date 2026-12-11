"""Characterization tests for MainWindow's pointer-readout and mouse-dispatch
path. `histoHover`, `getPointerInfo`, `_blankHoverLabels`, `on_press`,
`on_release` and the asynchronous gate-name pair."""

import logging
import os
import sys
import types

import matplotlib
matplotlib.use("Agg", force=True)
from matplotlib.figure import Figure

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../gui'))
sys.path.insert(0, os.path.dirname(__file__))

import gui_stubs
from services.spectrum_store import SpectrumStore
from services.log_throttle import LogThrottle


class FakeLabel:
    def __init__(self):
        self._text = ""
        self.set_calls = 0

    def text(self):
        return self._text

    def setText(self, value):
        self._text = value
        self.set_calls += 1


class FakeAction:
    def __init__(self):
        self.emitted = 0
        self.checked = True
        self.triggered = types.SimpleNamespace(emit=self._emit)

    def _emit(self):
        self.emitted += 1

    def setChecked(self, value):
        self.checked = value


class FakeButton:
    def __init__(self):
        self.down = True

    def setDown(self, value):
        self.down = value


class FakePlot:
    """The per-tab plot widget: a REAL matplotlib figure plus fake readout."""

    def __init__(self, npads=2):
        self.figure = Figure()
        for i in range(npads):
            self.figure.add_subplot(npads, 1, i + 1)
        self.h_dict_geo = {}
        self.histoLabel = FakeLabel()
        self.pointerLabel = FakeLabel()
        self.gateLabel = FakeLabel()
        self.zoomPress = False
        self.zoom_action = FakeAction()
        self.customZoomButton = FakeButton()
        self.isEnlarged = False
        self.selected_plot_index = None
        self.toCreateGate = False
        self.toEditGate = False
        self.toCreateSumRegion = False


class FakeTabs:
    def __init__(self):
        self.slots = {0: {}}
        self.zoom = {0: None}
        self.selected = {0: 0}

    def currentIndex(self):
        return 0

    def tabSlots(self, index):
        return self.slots[index]

    def zoomInfo(self, index):
        return self.zoom[index]

    def setZoomInfo(self, index, value):
        self.zoom[index] = value

    def selectedPad(self, index):
        return self.selected[index]


class Recorder:
    """Stands in for a service; records the calls the router makes."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args))
        return record


def fake_event(ax, x=0.0, y=0.0, button=1, dblclick=False, inaxes=True):
    ev = types.SimpleNamespace()
    ev.inaxes = ax if inaxes else None
    ev.xdata, ev.ydata = x, y
    ev.button, ev.dblclick = button, dblclick
    ev.guiEvent = None
    if ax is not None:
        ev.x, ev.y = ax.transData.transform([x, y])
    else:
        ev.x, ev.y = 0.0, 0.0
    return ev


@pytest.fixture
def win(monkeypatch):
    gui = gui_stubs.import_gui()
    w = gui.MainWindow.__new__(gui.MainWindow)
    w.logger = logging.getLogger("test.hover")
    w.spectra = SpectrumStore()
    w.wTab = FakeTabs()
    w.currentPlot = FakePlot()

    # These accessors live on ViewState; bind them back onto the window so
    # the unchanged test bodies keep driving MainWindow.
    from view_state import ViewState
    import types as _types
    w.view_state = ViewState(
        spectra=w.spectra,
        tabs=w.wTab,
        get_current_plot=lambda: w.currentPlot,
        applylistgate=lambda name: None,
        gate_name_fetched=_types.SimpleNamespace(emit=lambda *a: None),
        logger=w.logger,
    )
    for _name in ("getSpectrumStoreInfo", "setSpectrumViewInfo", "getSpectrumViewInfo",
                  "getSpectrumViewDict", "getSpectrumStoreDict", "nameFromIndex",
                  "setGeo", "getGeo", "setEnlargedSpectrum", "getEnlargedSpectrum",
                  "getAppliedGateName"):
        if _name not in w.__dict__:
            setattr(w, _name, getattr(w.view_state, _name))
    # the gate-name cache moved with its only reader; the hover slot that FILLS
    # it stayed here, so the test bodies keep reading it on the window
    for _attr in ("_gate_name_cache", "_gate_name_inflight", "_GATE_NAME_TTL"):
        monkeypatch.setattr(
            type(w), _attr,
            property(lambda self, a=_attr: getattr(self.view_state, a),
                     lambda self, v, a=_attr: setattr(self.view_state, a, v)),
            raising=False)
    w._hoveredSpectrumName = None
    w._hoverLogThrottle = LogThrottle(interval_secs=30.0)
    w._gate_name_cache = {}
    w._gate_name_inflight = set()
    w.mouse_x = None
    w.gate_manager = Recorder()
    w.sum_region_manager = Recorder()
    # the pad a gate / sum region was started on; None = no pad chosen yet
    w.gate_manager._active_gate_index = None
    w.sum_region_manager._active_sum_index = None
    w.fit_manager = types.SimpleNamespace(is_busy=lambda: False,
                                          calibration_click=lambda xdata, axes: False)
    w.plot_controller = Recorder()
    w.refreshed = []
    # the async refresh moved to ViewState with the cache (stage 9), and
    # getAppliedGateName calls it on that object — so the recorder goes there
    w._refreshGateNameAsync = w.refreshed.append
    w.view_state._refreshGateNameAsync = w.refreshed.append
    return w


def add_pad(win, name, index, dim=1, counts=None, minx=0.0, maxx=100.0, binx=10,
            parameters=("p1",), sp_type="1"):
    """Populate the store and the pad the way a connect + draw does."""
    if counts is None:
        counts = np.arange(binx + 2, dtype=float)
    win.spectra.set(name, dim=dim, binx=binx, minx=minx, maxx=maxx,
                    biny=binx, miny=minx, maxy=maxx, data=counts,
                    parameters=list(parameters), type=sp_type)
    win.setGeo(index, name)
    ax = win.currentPlot.figure.axes[index]
    ax.set_xlim(minx, maxx)
    ax.set_ylim(0, 100)
    win.setSpectrumViewInfo(axis=ax, index=index)
    return ax


def readout(win):
    return (win.currentPlot.histoLabel.text(),
            win.currentPlot.pointerLabel.text(),
            win.currentPlot.gateLabel.text())


BLANK = ("Spectrum: \nX: Y:", "Pointer:\nX: Y: Count: ", "Gate applied: \n")


# ------------------------------------------------------------ _setLabelText

def test_label_is_written_only_when_the_text_actually_changes(win):
    # every setText triggers a Qt relayout, and this runs per motion event
    label = FakeLabel()
    win._setLabelText(label, "same")
    win._setLabelText(label, "same")
    win._setLabelText(label, "different")
    assert label.set_calls == 2


# ------------------------------------------------------------- histoHover

def test_hover_outside_any_axes_leaves_the_readout_untouched(win):
    add_pad(win, "h1", 0)
    win.histoHover(fake_event(None, inaxes=False))
    assert readout(win) == ("", "", "")          # nothing written at all


def test_hover_over_a_1d_pad_reports_name_parameter_and_count(win):
    ax = add_pad(win, "h1", 0, counts=np.arange(12, dtype=float))
    win.histoHover(fake_event(ax, x=25.0, y=3.0))
    histo, pointer, _ = readout(win)
    assert histo == "Spectrum: h1\nX: p1"
    assert pointer.startswith("Pointer:\nX: 25.00")
    assert "Count:" in pointer


def test_hover_marks_a_gamma_spectrum_parameter_as_truncated(win):
    ax = add_pad(win, "g", 0, sp_type="g1", parameters=("p1", "p2"))
    win.histoHover(fake_event(ax, x=10.0))
    assert win.currentPlot.histoLabel.text() == "Spectrum: g\nX: p1, ..."


def test_hover_over_a_2d_pad_reports_both_axis_parameters(win):
    counts = np.arange(100, dtype=float).reshape(10, 10)
    ax = add_pad(win, "h2", 0, dim=2, counts=counts, parameters=("px", "py"),
                 sp_type="2")
    win.histoHover(fake_event(ax, x=25.0, y=35.0))
    assert win.currentPlot.histoLabel.text() == "Spectrum: h2\nX: px Y: py"


def test_hover_blanks_when_the_pad_names_a_spectrum_the_store_dropped(win):
    # PIN: the dim==1/dim==2 branches had no else, so the labels
    # kept the PREVIOUS pad's name and counts — a readout describing a spectrum
    # the pointer is not over, with nothing raised and nothing logged.
    ax0 = add_pad(win, "alive", 0)
    ax1 = add_pad(win, "ghost", 1)
    win.histoHover(fake_event(ax0, x=25.0))
    assert "alive" in win.currentPlot.histoLabel.text()

    win.spectra.remove("ghost")                  # deleted server-side
    win.histoHover(fake_event(ax1, x=25.0))
    assert readout(win) == BLANK
    assert win._hoveredSpectrumName is None


def test_hover_over_an_empty_pad_blanks_without_logging(win):
    # PIN: the expected misses are caught narrowly and stay
    # silent. Only the unexpected ones reach the log.
    add_pad(win, "h1", 0)
    empty_ax = win.currentPlot.figure.axes[1]    # no spectrum, no slot
    win.histoHover(fake_event(empty_ax, x=1.0))
    assert readout(win) == BLANK


def test_hover_logs_an_unexpected_error_once_behind_the_throttle(win, caplog):
    # PIN: a defect below used to look exactly like the pointer
    # leaving the axes. It is reported now — but at most once per interval, or
    # a broken store record would write a traceback per motion event.
    ax = add_pad(win, "h1", 0)

    def boom(*a, **k):
        raise RuntimeError("store is broken")
    win.getPointerInfo = boom

    with caplog.at_level(logging.WARNING, logger="test.hover"):
        for _ in range(5):
            win.histoHover(fake_event(ax, x=25.0))

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1                    # 5 events, 1 log line
    assert readout(win) == BLANK                 # and blanked every time


def test_hover_reports_the_cached_gate_name(win):
    ax = add_pad(win, "h1", 0)
    win._gate_name_cache["h1"] = ("gateA", __import__("time").monotonic())
    win.histoHover(fake_event(ax, x=25.0))
    assert win.currentPlot.gateLabel.text() == "Gate applied: gateA\n"


def test_hover_never_blocks_on_the_gate_lookup(win):
    # PIN: a cold cache answers immediately with no name
    # and schedules the fetch behind the readout. The hover path must never
    # wait on HTTP.
    ax = add_pad(win, "h1", 0)
    win.histoHover(fake_event(ax, x=25.0))
    assert win.currentPlot.gateLabel.text() == "Gate applied: \n"
    assert win.refreshed == ["h1"]


# ---------------------------------------------------------- getPointerInfo

def test_pointer_info_reads_bin_math_from_the_store_tier(win):
    # PIN: the store tier is the axis DEFINITION; the per-tab view
    # tier is the current zoom. Bin math that reads the view tier draws the
    # spectrum compressed into the zoomed window.
    counts = np.arange(12, dtype=float)
    ax = add_pad(win, "h1", 0, counts=counts, minx=0.0, maxx=100.0, binx=10)
    win.setSpectrumViewInfo(minx=40.0, maxx=60.0, index=0)   # a zoom
    x, y, count = win.getPointerInfo(fake_event(ax, x=25.0, y=1.0),
                                     "coordinates", 0)
    # bin from the STORE range: (25-0)/10 = 2, +1 for the underflow channel
    assert count == counts[3]


def test_pointer_info_clamps_a_position_left_of_the_axis(win):
    # a sliver left of minx used to make a negative index, which silently
    # wraps to the far end of the array and reports the wrong count
    counts = np.arange(12, dtype=float)
    ax = add_pad(win, "h1", 0, counts=counts, minx=0.0, maxx=100.0, binx=10)
    _, _, count = win.getPointerInfo(fake_event(ax, x=-5.0, y=1.0),
                                     "coordinates", 0)
    assert count == counts[1]                    # clamped to bin 0, +1 shift


def test_pointer_info_clamps_a_position_right_of_the_axis(win):
    counts = np.arange(12, dtype=float)
    ax = add_pad(win, "h1", 0, counts=counts, minx=0.0, maxx=100.0, binx=10)
    _, _, count = win.getPointerInfo(fake_event(ax, x=500.0, y=1.0),
                                     "coordinates", 0)
    assert count == counts[10]                   # clamped to the last bin


def test_pointer_info_returns_blanks_for_a_pad_with_no_data(win):
    win.spectra.set("empty", dim=1, binx=10, minx=0.0, maxx=100.0, biny=0,
                    miny=0.0, maxy=0.0, data=[], parameters=["p1"], type="1")
    win.setGeo(0, "empty")
    ax = win.currentPlot.figure.axes[0]
    win.setSpectrumViewInfo(axis=ax, index=0)
    assert win.getPointerInfo(fake_event(ax, x=25.0), "coordinates", 0) == ['', '', '']


def test_pointer_info_answers_for_the_enlarged_pad_whatever_index_it_is_given(win):
    counts = np.arange(12, dtype=float)
    add_pad(win, "h1", 0, counts=counts)
    ax1 = add_pad(win, "h2", 1, counts=counts * 10)
    win.setEnlargedSpectrum(1, "h2")
    _, _, count = win.getPointerInfo(fake_event(ax1, x=25.0), "coordinates", 0)
    assert count == (counts * 10)[3]             # index 0 ignored while enlarged


# ------------------------------------------------------------ on_press

def test_press_outside_the_axes_cancels_an_armed_zoom(win):
    win.currentPlot.zoomPress = True
    win.cleanPopupExit = lambda *a: None
    win.on_press(fake_event(None, inaxes=False))
    assert win.currentPlot.zoomPress is False
    assert win.currentPlot.zoom_action.emitted == 1
    assert win.currentPlot.zoom_action.checked is False
    assert win.currentPlot.customZoomButton.down is False


def test_press_on_a_colorbar_is_ignored(win):
    add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    bar = win.currentPlot.figure.add_subplot(313)
    bar.set_label("colorbar_0")
    win.on_press(fake_event(bar, x=1.0))
    assert win.currentPlot.selected_plot_index is None


def test_press_selects_the_pad_under_the_pointer(win):
    ax = add_pad(win, "h1", 1)
    win.cleanPopupExit = lambda *a: None
    win.on_singleclick = lambda idx: None
    win.on_press(fake_event(ax, x=25.0))
    assert win.currentPlot.selected_plot_index == 1


def test_press_routes_a_gate_click_to_the_gate_manager(win):
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(fake_event(ax, x=25.0, button=1))
    assert [c[0] for c in win.gate_manager.calls] == ["on_singleclick_gate"]

    win.gate_manager.calls.clear()
    win.on_press(fake_event(ax, x=25.0, button=3))
    assert [c[0] for c in win.gate_manager.calls] == ["on_singleclick_gate_right"]


def test_press_routes_a_sum_region_click_with_the_spectrum_name(win):
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateSumRegion = True
    win.on_press(fake_event(ax, x=25.0, button=1))
    call = win.sum_region_manager.calls[0]
    assert call[0] == "on_singleclick_sumRegion"
    assert call[1][2] == "h1"                    # name resolved, not the index


def test_press_while_enlarged_uses_the_selected_pad_not_the_axes_index(win):
    ax = add_pad(win, "h1", 1)
    win.cleanPopupExit = lambda *a: None
    win.on_singleclick = lambda idx: None
    win.currentPlot.isEnlarged = True
    win.wTab.selected[0] = 7
    win.on_press(fake_event(ax, x=25.0))
    assert win.currentPlot.selected_plot_index == 7


def outside_event(ax, side, button=1, by=8.0):
    """A press `by` pixels outside the frame of `ax`, on `side`, halfway
    along that edge; inaxes is None as matplotlib reports it."""
    box = ax.bbox
    x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    x = {"left": box.x0 - by, "right": box.x1 + by}.get(side, x)
    y = {"below": box.y0 - by, "above": box.y1 + by}.get(side, y)
    ev = types.SimpleNamespace(inaxes=None, xdata=None, ydata=None, x=x, y=y,
                               button=button, dblclick=False, guiEvent=None)
    return ev


@pytest.mark.parametrize("mode,manager,method", [
    ("toCreateGate", "gate_manager", "on_singleclick_gate"),
    ("toCreateSumRegion", "sum_region_manager", "on_singleclick_sumRegion"),
])
@pytest.mark.parametrize("side,expected", [("left", 0.0), ("right", 100.0)])
def test_press_outside_the_frame_while_making_picks_the_end_of_the_shown_range(
        win, mode, manager, method, side, expected):
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    setattr(win.currentPlot, mode, True)
    win.on_press(outside_event(ax, side))
    (name, args), = getattr(win, manager).calls
    assert name == method
    event, index = args[0], args[1]
    assert index == 0 and event.inaxes is ax
    assert event.xdata == expected


def test_press_outside_takes_the_shown_range_not_the_full_one(win):
    ax = add_pad(win, "h1", 0)                   # spectrum 0-100
    ax.set_xlim(20.0, 60.0)                      # zoomed in
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(outside_event(ax, "left"))
    win.on_press(outside_event(ax, "right"))
    assert [c[1][0].xdata for c in win.gate_manager.calls] == [20.0, 60.0]


def test_press_below_the_frame_keeps_x_and_takes_the_bottom_of_y(win):
    ax = add_pad(win, "h2d", 0, dim=2, sp_type="2")
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(outside_event(ax, "below"))
    event = win.gate_manager.calls[0][1][0]
    assert event.xdata == pytest.approx(50.0) and event.ydata == 0.0


def test_press_outside_goes_to_the_nearest_frame(win):
    add_pad(win, "h1", 0)                        # the two pads are stacked
    lower = add_pad(win, "h2", 1)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(outside_event(lower, "right"))
    event, index = win.gate_manager.calls[0][1]
    assert index == 1 and event.inaxes is lower and event.xdata == 100.0


@pytest.mark.parametrize("mode,manager,attr", [
    ("toCreateGate", "gate_manager", "_active_gate_index"),
    ("toCreateSumRegion", "sum_region_manager", "_active_sum_index"),
])
def test_press_outside_goes_to_the_pad_being_worked_on_not_the_nearest(
        win, mode, manager, attr):
    upper = add_pad(win, "h1", 0)                # the two pads are stacked
    lower = add_pad(win, "h2", 1)
    win.cleanPopupExit = lambda *a: None
    setattr(win.currentPlot, mode, True)
    setattr(getattr(win, manager), attr, 0)      # started on the upper pad
    win.on_press(outside_event(lower, "above", by=2.0))   # nearer the lower pad
    event, index = getattr(win, manager).calls[0][1][:2]
    assert index == 0 and event.inaxes is upper
    assert event.xdata == pytest.approx(50.0) and event.ydata == 0.0


def test_press_past_the_enlarged_colorbar_is_the_right_end_of_the_spectrum(win):
    """The enlarged view's colorbar has no "colorbar_" label; it must not be
    taken for the frame."""
    ax = add_pad(win, "h2d", 0, dim=2, sp_type="2")
    bar = win.currentPlot.figure.axes[1]         # stands in for the unlabelled colorbar
    bar.set_position([0.92, 0.55, 0.03, 0.35])   # right of the frame, as in the GUI
    ax.set_position([0.10, 0.55, 0.80, 0.35])
    bar.set_xlim(0.0, 1.0)
    win.currentPlot.isEnlarged = True
    win.setEnlargedSpectrum(0, "h2d")
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(outside_event(bar, "right"))    # beyond the colorbar
    event, index = win.gate_manager.calls[0][1]
    assert index == 0 and event.inaxes is ax and event.xdata == 100.0


def test_press_on_the_enlarged_colorbar_while_making_is_the_right_end(win):
    ax = add_pad(win, "h2d", 0, dim=2, sp_type="2")
    bar = win.currentPlot.figure.axes[1]
    bar.set_position([0.92, 0.55, 0.03, 0.35])
    ax.set_position([0.10, 0.55, 0.80, 0.35])
    win.currentPlot.isEnlarged = True
    win.setEnlargedSpectrum(0, "h2d")
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateSumRegion = True
    box = bar.bbox
    win.on_press(types.SimpleNamespace(
        inaxes=bar, xdata=0.5, ydata=0.5, x=(box.x0 + box.x1) / 2,
        y=(box.y0 + box.y1) / 2, button=1, dblclick=False, guiEvent=None))
    event, index = win.sum_region_manager.calls[0][1][:2]
    assert index == 0 and event.inaxes is ax and event.xdata == 100.0


def test_press_on_the_enlarged_colorbar_when_not_making_is_as_before(win):
    add_pad(win, "h2d", 0, dim=2, sp_type="2")
    bar = win.currentPlot.figure.axes[1]
    win.currentPlot.isEnlarged = True
    win.setEnlargedSpectrum(0, "h2d")
    win.cleanPopupExit = lambda *a: None
    selected = []
    win.on_singleclick = selected.append
    win.on_press(fake_event(bar, x=0.5, y=0.5))
    assert selected == [0]


def test_press_on_a_colorbar_while_making_is_the_right_end(win):
    ax = add_pad(win, "h2d", 0, dim=2, sp_type="2")
    bar = win.currentPlot.figure.axes[1]         # stands in for the pad's colorbar
    bar.set_label("colorbar_0")
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateSumRegion = True
    box = ax.bbox
    win.on_press(types.SimpleNamespace(
        inaxes=bar, xdata=0.5, ydata=0.5, x=box.x1 + 30, y=(box.y0 + box.y1) / 2,
        button=1, dblclick=False, guiEvent=None))
    event, index = win.sum_region_manager.calls[0][1][:2]
    assert index == 0 and event.xdata == 100.0


def test_hidden_pads_are_not_candidates(win):
    """Enlarging hides the pads instead of removing them."""
    hidden = add_pad(win, "h1", 0)
    shown = add_pad(win, "h2", 1)
    hidden.set_visible(False)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.on_press(outside_event(hidden, "left"))  # nearer the hidden pad
    event, index = win.gate_manager.calls[0][1]
    assert event.inaxes is shown and index == 1 and event.xdata == 0.0


def test_press_outside_when_not_making_does_nothing(win):
    ax = add_pad(win, "h1", 0)
    cleaned, selected = [], []
    win.cleanPopupExit = lambda *a: cleaned.append(a)
    win.on_singleclick = selected.append
    win.on_press(outside_event(ax, "left"))
    assert cleaned == [] and selected == []
    assert win.gate_manager.calls == [] and win.currentPlot.selected_plot_index is None


def test_press_outside_after_the_popup_was_closed_does_nothing(win):
    """cleanPopupExit ends the making when the popup was closed with [X];
    the press then must not select the nearest pad either."""
    ax = add_pad(win, "h1", 0)
    win.currentPlot.toCreateGate = True
    def closed(*a):
        win.currentPlot.toCreateGate = False
    win.cleanPopupExit = closed
    selected = []
    win.on_singleclick = selected.append
    win.on_press(outside_event(ax, "left"))
    assert selected == [] and win.gate_manager.calls == []


# ------------------------------------------------------------ on_release

def test_release_ends_an_active_zoom_and_defers_the_limit_update(win):
    win.currentPlot.zoomPress = True
    win.on_release(fake_event(None, inaxes=False))
    assert win.currentPlot.zoomPress is False
    assert win.currentPlot.zoom_action.emitted == 1
    assert win.currentPlot.customZoomButton.down is False


def test_release_without_an_active_zoom_does_nothing(win):
    win.currentPlot.zoomPress = False
    win.on_release(fake_event(None, inaxes=False))
    assert win.currentPlot.zoom_action.emitted == 0


# ------------------------------------------- asynchronous gate-name refresh

@pytest.fixture
def gate_win(win):
    win.refreshed = []
    win.connection_manager = types.SimpleNamespace(
        applylistgate=lambda name: win.gate_reply)
    win.gate_reply = []
    win._gateNameFetched = types.SimpleNamespace(
        emit=lambda name, gate: win._on_gate_name_fetched(name, gate))
    # The async refresh moved to ViewState with the cache (stage 9). Point that
    # object at this fixture's REST double and signal double, then expose the
    # real method on the window — the base fixture stubbed it out.
    win.view_state._applylistgate = lambda name: win.connection_manager.applylistgate(name)
    win.view_state._gate_name_fetched = win._gateNameFetched
    win._refreshGateNameAsync = win.view_state._refreshGateNameAsync
    return win


def test_fetched_gate_name_lands_in_the_cache(gate_win):
    gate_win._on_gate_name_fetched("h1", [{"gate": "gateA"}])
    assert gate_win._gate_name_cache["h1"][0] == "gateA"


@pytest.mark.parametrize("reply", [None, [], [{"gate": "-TRUE-"}],
                                   [{"gate": "-Ungated-"}]])
def test_an_ungated_spectrum_caches_as_no_gate(gate_win, reply):
    gate_win._on_gate_name_fetched("h1", reply)
    assert gate_win._gate_name_cache["h1"][0] is None


def test_a_malformed_reply_caches_as_no_gate_instead_of_raising(gate_win):
    gate_win._on_gate_name_fetched("h1", [{"not_a_gate_key": 1}])
    assert gate_win._gate_name_cache["h1"][0] is None


def test_the_label_is_corrected_only_while_the_pointer_is_still_there(gate_win):
    gate_win._hoveredSpectrumName = "h1"
    gate_win._on_gate_name_fetched("h1", [{"gate": "gateA"}])
    assert gate_win.currentPlot.gateLabel.text() == "Gate applied: gateA\n"

    gate_win.currentPlot.gateLabel.setText("Gate applied: gateA\n")
    gate_win._hoveredSpectrumName = "somewhere-else"
    gate_win._on_gate_name_fetched("h1", [{"gate": "gateB"}])
    assert gate_win.currentPlot.gateLabel.text() == "Gate applied: gateA\n"


def test_a_second_request_for_a_spectrum_already_in_flight_is_dropped(gate_win):
    # one fetch per spectrum, however many motion events arrive meanwhile
    gate_win._gate_name_inflight.add("h1")
    gate_win._refreshGateNameAsync("h1")
    assert gate_win._gate_name_inflight == {"h1"}


def test_a_completed_fetch_clears_the_inflight_marker(gate_win):
    gate_win._gate_name_inflight.add("h1")
    gate_win._on_gate_name_fetched("h1", [{"gate": "gateA"}])
    assert "h1" not in gate_win._gate_name_inflight


# ------------------------------------------------ presses while a fit runs

def test_press_is_ignored_while_a_fit_is_running(win):
    """A fit pumps the event loop so Abort stays clickable, which lets every
    canvas press through mid-fit. Gate/sum-region/select presses must be
    dropped while FitManager reports busy."""
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.fit_manager.is_busy = lambda: True
    win.on_press(fake_event(ax, x=25.0, button=1))
    assert win.gate_manager.calls == []

    win.currentPlot.toCreateGate = False
    selected = []
    win.on_singleclick = selected.append
    win.on_press(fake_event(ax, x=25.0, button=1))
    win.on_press(fake_event(ax, x=25.0, button=1, dblclick=True))
    assert selected == []

    # mutation check: the same presses route once the fit is over
    win.fit_manager.is_busy = lambda: False
    win.on_press(fake_event(ax, x=25.0, button=1))
    assert selected == [0]


def test_press_while_a_fit_is_running_touches_no_window_state(win):
    """The busy gate must sit above the two mutations on_press makes on its
    way in: the popup reset and the pad selection. A mid-fit click may not
    change which pad is selected."""
    ax = add_pad(win, "h1", 0)
    cleaned = []
    win.cleanPopupExit = lambda *a: cleaned.append(a)
    win.currentPlot.selected_plot_index = 7
    win.fit_manager.is_busy = lambda: True
    win.on_press(fake_event(ax, x=25.0, button=1))
    assert cleaned == []
    assert win.currentPlot.selected_plot_index == 7


def test_calibration_click_still_lands_while_a_fit_is_running(win, monkeypatch):
    """The energy-calibration ctrl+click happens INSIDE the fit; the busy gate
    must sit below it, or calibration could never collect a point."""
    gui = gui_stubs.import_gui()
    monkeypatch.setattr(gui.Qt, "ControlModifier", 0x04000000, raising=False)
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    picked = []
    win.fit_manager = types.SimpleNamespace(
        is_busy=lambda: True,
        calibration_click=lambda xdata, axes: picked.append((xdata, axes)) or True)
    ev = fake_event(ax, x=25.0, button=1)
    ev.guiEvent = types.SimpleNamespace(modifiers=lambda: 0x04000000)
    win.on_press(ev)
    assert picked == [(25.0, ax)]
    assert win.gate_manager.calls == []


def test_a_ctrl_click_nobody_is_calibrating_on_falls_through(win, monkeypatch):
    """FitManager answers False when no calibration is collecting points on
    that axes; the press then routes as usual instead of being swallowed."""
    gui = gui_stubs.import_gui()
    monkeypatch.setattr(gui.Qt, "ControlModifier", 0x04000000, raising=False)
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    ev = fake_event(ax, x=25.0, button=1)
    ev.guiEvent = types.SimpleNamespace(modifiers=lambda: 0x04000000)
    win.on_press(ev)
    assert [c[0] for c in win.gate_manager.calls] == ["on_singleclick_gate"]


def test_a_consumed_calibration_click_is_not_routed_anywhere_else(win, monkeypatch):
    """When FitManager takes the ctrl+click, on_press must stop: with a gate
    editor open the same press would otherwise also place a gate point."""
    gui = gui_stubs.import_gui()
    monkeypatch.setattr(gui.Qt, "ControlModifier", 0x04000000, raising=False)
    ax = add_pad(win, "h1", 0)
    win.cleanPopupExit = lambda *a: None
    win.currentPlot.toCreateGate = True
    win.fit_manager = types.SimpleNamespace(is_busy=lambda: False,
                                            calibration_click=lambda xdata, axes: True)
    ev = fake_event(ax, x=25.0, button=1)
    ev.guiEvent = types.SimpleNamespace(modifiers=lambda: 0x04000000)
    win.on_press(ev)
    assert win.gate_manager.calls == []


# ------------------------------------------------------------ on_scroll

SHIFT, CTRL = 0x02000000, 0x04000000


def _scroll_event(ax, step=-1.0, inaxes=True, mods=None, x=0.0):
    ev = fake_event(ax, x=x, inaxes=inaxes)
    ev.step = step
    if mods is not None:
        ev.guiEvent = types.SimpleNamespace(modifiers=lambda: mods)
    return ev


def test_plain_scroll_zooms_x_around_the_cursor_on_the_pad_under_it(win):
    add_pad(win, "h0", 0)
    ax = add_pad(win, "h1", 1)
    win.on_scroll(_scroll_event(ax, step=-1.0, x=25.0))
    assert win.plot_controller.calls == [("scrollZoomX", (1, -1.0, 25.0))]
    win.plot_controller.calls.clear()
    win.on_scroll(_scroll_event(ax, step=1.0, mods=0, x=30.0))     # no modifier held
    assert win.plot_controller.calls == [("scrollZoomX", (1, 1.0, 30.0))]


def test_shift_scroll_slides_the_x_range(win):
    add_pad(win, "h0", 0)
    ax = add_pad(win, "h1", 1)
    win.on_scroll(_scroll_event(ax, step=-1.0, mods=SHIFT))
    assert win.plot_controller.calls == [("scrollXAxis", (1, -1.0))]


def test_ctrl_scroll_is_the_plus_minus_buttons_on_the_pad_under_the_cursor(win):
    add_pad(win, "h0", 0)
    ax = add_pad(win, "h1", 1)
    win.on_scroll(_scroll_event(ax, step=1.0, mods=CTRL))          # wheel up = "+"
    win.on_scroll(_scroll_event(ax, step=-1.0, mods=CTRL))         # wheel down = "-"
    assert win.plot_controller.calls == [("zoomInOut", ("in", 1)),
                                         ("zoomInOut", ("out", 1))]


def test_scroll_while_enlarged_uses_the_selected_pad(win):
    ax = add_pad(win, "h1", 1)
    win.currentPlot.isEnlarged = True
    win.wTab.selected[0] = 7
    win.on_scroll(_scroll_event(ax, x=5.0))
    win.on_scroll(_scroll_event(ax, mods=SHIFT))
    win.on_scroll(_scroll_event(ax, mods=CTRL))
    assert win.plot_controller.calls == [("scrollZoomX", (7, -1.0, 5.0)),
                                         ("scrollXAxis", (7, -1.0)),
                                         ("zoomInOut", ("out", 7))]


def test_scroll_outside_the_axes_or_during_a_fit_is_ignored(win):
    ax = add_pad(win, "h1", 1)
    win.on_scroll(_scroll_event(None, inaxes=False))
    win.fit_manager.is_busy = lambda: True
    for mods in (None, SHIFT, CTRL):
        win.on_scroll(_scroll_event(ax, mods=mods))
    assert win.plot_controller.calls == []
