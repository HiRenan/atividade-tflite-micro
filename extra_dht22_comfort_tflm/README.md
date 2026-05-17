# Extra - DHT22 + dataset novo + TFLite Micro no ESP32-S3/Wokwi

Este projeto implementa o extra da atividade: uma nova aplicacao com **sensor DHT22**, **dataset novo** e **modelo TFLite proprio**.

A aplicacao le temperatura e umidade do DHT22 no Wokwi, normaliza os dados e executa um classificador TFLite Micro embarcado para indicar uma classe de conforto ambiental:

- `FRIO_SECO`
- `CONFORTAVEL`
- `QUENTE_UMIDO`

## Circuito

| DHT22 | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SDA/DATA | GPIO4 |

## Arquivos principais

- `main/main.cc`: leitura do DHT22 + inferencia TFLite Micro.
- `main/model_data.cc` / `main/model_data.h`: modelo TFLite convertido em array C/C++.
- `main/dht22_comfort_model.tflite`: modelo em formato FlatBuffer TFLite.
- `dataset/dht22_comfort_dataset.csv`: dataset gerado para treino/teste.
- `tools/generate_dht22_model.py`: script para recriar dataset, treinar e exportar o modelo.
- `extra_dht22_comfort_training_colab.ipynb`: notebook TensorFlow/Keras alternativo para demonstrar o retreino em Colab.

## Metricas do modelo gerado

- Acuracia no dataset sintetico: `0.9733`
- Amostras no dataset: `1500`
- Tamanho do modelo: `580` bytes

## Como compilar

```powershell
idf.py set-target esp32s3
idf.py build
```

Se aparecer erro relacionado a ESP-NN no Wokwi, rode:

```powershell
python tools/patch_disable_esp_nn.py
idf.py fullclean
idf.py build
```

## Como simular

Depois do build:

1. `Ctrl + Shift + P`
2. `Wokwi: Start Simulator`
3. Clique no DHT22 durante a simulacao para alterar temperatura/umidade e observe a mudanca de classe no monitor serial.

## Saida esperada

```text
Aplicacao extra iniciada: DHT22 + TFLite Micro no ESP32-S3/Wokwi.
DHT22 + TFLM | temp=24.00 C | umidade=55.00 % | norm=[0.467, 0.550] | logits=[...] | classe=CONFORTAVEL
```
