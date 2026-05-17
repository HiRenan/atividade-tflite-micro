# Pacote da Atividade - TensorFlow Lite Micro Hello World + Extra DHT22

Este pacote tem duas pastas de projeto ESP-IDF:

1. `hello_world_tflm_wokwi`: reproduz o Hello World com TFLite Micro no Wokwi.
2. `extra_dht22_comfort_tflm`: implementa o extra com sensor DHT22, dataset novo e modelo TFLite proprio.

Abra uma pasta de cada vez no VS Code.

## Sequencia recomendada

1. Abra `hello_world_tflm_wokwi` no VS Code.
2. Rode `idf.py set-target esp32s3`.
3. Rode `idf.py build`.
4. Rode `Wokwi: Start Simulator`.
5. Tire print da tela do Wokwi rodando o Hello World.
6. Abra `extra_dht22_comfort_tflm` e repita o build/simulacao se quiser entregar o extra.

## Prints para entregar

- Wokwi rodando o Hello World.
- Monitor serial com linhas `Hello World TFLM`.
- Build sem erros (`Project build complete`).
- Para o extra: Wokwi com DHT22 e monitor serial com `DHT22 + TFLM`.

## Observacao sobre ESP-IDF

A biblioteca `espressif/esp-tflite-micro` e instalada pelo ESP Component Manager durante o build. Se houver erro com a versao ESP-IDF v6.0.1, instale tambem ESP-IDF v5.5.x no ESP-IDF Installation Manager e selecione essa versao para estes projetos.

## Metricas geradas

- Hello World MAE: 0.006668; RMSE: 0.007952; modelo: 2288 bytes.
- Extra DHT22 acuracia: 0.9733; dataset: 1500 amostras; modelo: 580 bytes.
