"""Switching to a tab draws it at once. The auto-update worker waits one
interval before its first tick, so without this the tab keeps the counts
from when it was last shown for that long (for ever with "Inf.")."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../gui'))
sys.path.insert(0, os.path.dirname(__file__))

import gui_stubs


@pytest.fixture
def win():
    w = gui_stubs.bare_window("test.tab_switch")
    w.order = []
    w.fit_manager = types.SimpleNamespace(is_busy=lambda: False)
    w.connection_manager = types.SimpleNamespace(_stop_auto_thread=lambda: None)
    w.currentPlot = types.SimpleNamespace(
        toCreateGate=False, toEditGate=False, toCreateSumRegion=False, zoomPress=False)
    w.gatePopup = types.SimpleNamespace(isVisible=lambda: False)
    w.sumRegionPopup = types.SimpleNamespace(isVisible=lambda: False)
    w.wTab = types.SimpleNamespace(setCurrentIndex=lambda i: None, count=lambda: 3)
    w.tabGeoWidgetAndFlags = lambda i: None
    w.bindDynamicSignal = lambda: None
    w.plot_controller = types.SimpleNamespace(
        removeRectangle=lambda: None,
        updatePlot=lambda: w.order.append("updatePlot"))
    w.autoUpdateStart = lambda: w.order.append("autoUpdateStart")
    w.geo = {0: "h1", 1: "h2"}
    w.axes = {0: object(), 1: object()}
    w.view_state = types.SimpleNamespace(
        getGeo=lambda: w.geo,
        getSpectrumViewInfo=lambda key, index=None: w.axes.get(index))
    return w


def test_switching_to_a_tab_with_spectra_draws_it_then_restarts_auto_update(win):
    win.clickedTab(0)
    assert win.order == ["updatePlot", "autoUpdateStart"]   # once, not per pad


def test_switching_to_an_empty_tab_draws_nothing(win):
    win.geo = {0: None}
    win.clickedTab(0)
    assert win.order == []


def test_switching_to_a_tab_whose_pads_are_not_built_draws_nothing(win):
    win.axes = {}
    win.clickedTab(0)
    assert win.order == []
