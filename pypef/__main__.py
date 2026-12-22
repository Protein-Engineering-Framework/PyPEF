# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Entry point for `python -m pypef`, equivalent to the `pypef` command.
"""

from pypef.main import run_main


# Guarded as spawned worker processes (Windows) may re-import the main module
if __name__ == '__main__':
    run_main()
