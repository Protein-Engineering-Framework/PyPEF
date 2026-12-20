import sys
from unittest.mock import patch

import pytest


@pytest.mark.pip_specific
@pytest.mark.parametrize('argv, expected', [
    (['pypef-gui'], False),
    (['pypef-gui', '/x/torch/_inductor/compile_worker/__main__.py', '--workers=8'], True),
    (['pypef-gui', '-c', 'from multiprocessing.resource_tracker import main; main(5)'], True),
    (['pypef-gui', '-m', 'some.module'], True),
    (['pypef-gui', '-B', '-s', '-c', 'pass'], True),
    (['pypef-gui', '/data/variants.csv'], False),
])
def test_is_interpreter_invocation(argv, expected):
    from pypef.gui.qt_window import is_interpreter_invocation
    assert is_interpreter_invocation(argv) is expected


@pytest.mark.pip_specific
def test_frozen_build_started_as_interpreter_exits_without_window(monkeypatch):
    # A library spawning workers via [sys.executable, ...] must not get a second GUI
    from pypef.gui import qt_window
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'argv', ['pypef-gui', '/x/compile_worker/__main__.py', '--workers=8'])
    with patch.object(qt_window, 'QApplication') as qapp, pytest.raises(SystemExit) as exc:
        qt_window.run_app()
    assert exc.value.code == 1
    qapp.assert_not_called()


@pytest.mark.pip_specific
def test_guard_inactive_when_not_frozen(monkeypatch):
    from pypef.gui import qt_window
    monkeypatch.delattr(sys, 'frozen', raising=False)
    monkeypatch.setattr(sys, 'argv', ['pypef-gui', '-c', 'pass'])
    with patch.object(qt_window, 'QApplication', side_effect=RuntimeError('GUI started')):
        with pytest.raises(RuntimeError, match='GUI started'):
            qt_window.run_app()
