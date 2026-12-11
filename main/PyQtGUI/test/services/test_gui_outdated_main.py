"""A user's Main.py from an older CutiePie is not run by the launcher
(standalone/gui.cpp), which starts the installed one and leaves the two paths
in sys.cutiepie_outdated_main; the window then says so in a popup."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../gui'))
sys.path.insert(0, os.path.dirname(__file__))

import gui_stubs

INFO = ("/home/user/work/Main.py", "/usr/opt/cutiepie/Skel/Main.py")


class FakeMessageBox:
    def __init__(self):
        self.shown = []

    def warning(self, parent, title, text):
        self.shown.append((parent, title, text))


@pytest.fixture
def gui(monkeypatch):
    module = gui_stubs.import_gui()
    monkeypatch.setattr(module, "QMessageBox", FakeMessageBox())
    monkeypatch.delattr(sys, "cutiepie_outdated_main", raising=False)
    return module


def test_message_names_the_old_file_and_the_one_to_copy(gui):
    text = gui.outdated_main_message(INFO)
    assert INFO[0] in text and INFO[1] in text
    assert "older CutiePie" in text


@pytest.mark.parametrize("info", [None, "", (), ("only one",), 7])
def test_no_message_when_the_launcher_left_nothing_usable(gui, info):
    assert gui.outdated_main_message(info) is None


def test_popup_is_shown_when_the_launcher_refused_a_main(gui, monkeypatch):
    monkeypatch.setattr(sys, "cutiepie_outdated_main", INFO, raising=False)
    win = gui_stubs.bare_window("test.outdated_main")
    win._warnOutdatedMain()
    (parent, title, text), = gui.QMessageBox.shown
    assert parent is win and title == "Main.py is out of date"
    assert text == gui.outdated_main_message(INFO)


def test_no_popup_on_a_normal_start(gui):
    win = gui_stubs.bare_window("test.outdated_main")
    win._warnOutdatedMain()
    assert gui.QMessageBox.shown == []


def test_the_launcher_recognises_the_old_main_by_algo_factory():
    """The marker the launcher looks for is gone from the current Main.py, or
    it would refuse its own Skel copy."""
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "..", "..", "gui", "Main.py"), encoding="utf-8") as fh:
        assert "algo_factory" not in fh.read()
    with open(os.path.join(here, "..", "..", "standalone", "gui.cpp"), encoding="utf-8") as fh:
        assert 'line.find("algo_factory")' in fh.read()
