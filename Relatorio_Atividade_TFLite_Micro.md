# Relatorio da Atividade Pratica - TensorFlow Lite Micro Hello World

## Objetivo
Reproduzir o Hello World com TensorFlow Lite Micro no ESP32-S3/Wokwi, capturar print da simulacao e analisar o codigo/documentacao. Como extra, foi criada uma aplicacao com DHT22, dataset novo e modelo TFLite proprio.

## Projetos
- `hello_world_tflm_wokwi`: modelo TFLite Micro que aproxima seno e imprime no monitor serial.
- `extra_dht22_comfort_tflm`: sensor DHT22 + classificador de conforto ambiental.

## Metricas
- Hello World: MAE 0.006668, RMSE 0.007952, modelo 2288 bytes.
- Extra DHT22: acuracia 0.9733, dataset 1500 amostras, modelo 580 bytes.

## Analise resumida
O codigo embarca o modelo como array C/C++, valida o schema TFLite, registra apenas FULLY_CONNECTED, aloca tensor_arena estaticamente e executa `interpreter->Invoke()` em loop. No extra, a leitura do DHT22 e feita por `dht_read_float_data()`, temperatura e umidade sao normalizadas e enviadas para o modelo TFLite.

## Prints a inserir
- Wokwi rodando o Hello World.
- Monitor serial com `Hello World TFLM`.
- Build sem erros.
- Extra: Wokwi com DHT22 e monitor serial com `DHT22 + TFLM`.
