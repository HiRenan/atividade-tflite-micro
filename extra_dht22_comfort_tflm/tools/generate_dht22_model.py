#!/usr/bin/env python3
"""Regenerates the DHT22 comfort dataset and TFLite model.

For the delivered project, the generated files are already present in main/ and dataset/.
This script documents/reproduces the new dataset + model export step used for the extra.
"""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
package_script = root.parent / '_modelo_export_util.py'
if not package_script.exists():
    print('Use the delivered dataset/model already included, or run the package-level _modelo_export_util.py from the root bundle.')
    sys.exit(0)
subprocess.check_call([sys.executable, str(package_script), 'dht22', str(root)])
