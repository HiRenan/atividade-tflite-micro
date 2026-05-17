#!/usr/bin/env python3
"""Disable ESP-NN compile flag in managed esp-tflite-micro component when Wokwi cannot simulate it.
Run this after the first `idf.py build` downloads managed_components.
"""
from pathlib import Path

candidates = list(Path('managed_components').glob('**/CMakeLists.txt'))
if not candidates:
    print('managed_components ainda nao existe. Rode idf.py build uma vez antes deste script.')
    raise SystemExit(1)

changed = False
for path in candidates:
    text = path.read_text(errors='ignore')
    if 'ESP_NN' not in text:
        continue
    new = text
    new = new.replace('target_compile_options(${COMPONENT_LIB} PRIVATE -DESP_NN)', '# target_compile_options(${COMPONENT_LIB} PRIVATE -DESP_NN)  # disabled for Wokwi')
    new = new.replace('target_compile_options(${COMPONENT_LIB}  PRIVATE  -DESP_NN)', '# target_compile_options(${COMPONENT_LIB}  PRIVATE  -DESP_NN)  # disabled for Wokwi')
    new = new.replace('-DESP_NN', '# -DESP_NN  # disabled for Wokwi') if new == text else new
    if new != text:
        path.write_text(new)
        print(f'ESP-NN desabilitado em: {path}')
        changed = True

if not changed:
    print('Nenhuma linha ESP_NN conhecida foi alterada. Talvez o componente atual ja nao use ESP-NN ou o formato mudou.')
else:
    print('Agora rode: idf.py fullclean && idf.py build')
