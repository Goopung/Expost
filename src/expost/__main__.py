# -*- coding: utf-8 -*-
"""``python -m expost ...`` runs the command line (see :mod:`expost.cli`)."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == '__main__':
    sys.exit(main())
