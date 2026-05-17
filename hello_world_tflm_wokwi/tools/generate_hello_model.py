#!/usr/bin/env python3
"""Regenerates the Hello World sine model.

For the delivered project, the generated files are already present in main/.
This script documents/reproduces the training/export step used for the activity.
It uses scikit-learn for a compact regression network and writes a TFLite FlatBuffer
with FULLY_CONNECTED ops only.
"""
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
package_script = root.parent / '_modelo_export_util.py'
if not package_script.exists():
    print('Use the delivered model already in main/model_data.cc, or run the package-level _modelo_export_util.py from the root bundle.')
    sys.exit(0)
subprocess.check_call([sys.executable, str(package_script), 'hello', str(root)])
