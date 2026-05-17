# Atividade - TFLite Micro Hello World no ESP32-S3 com Wokwi

Este projeto reproduz o fluxo do **Hello World** com TensorFlow Lite Micro no ESP-IDF e Wokwi.

O programa carrega um modelo `.tflite` embarcado em `main/model_data.cc`, executa inferencia com o operador `FULLY_CONNECTED` e imprime no monitor serial a aproximacao da funcao seno.

## Arquivos principais

- `main/main.cc`: inicializa o TensorFlow Lite Micro, registra o operador `FULLY_CONNECTED`, aloca a tensor arena e executa inferencias periodicas.
- `main/model_data.cc` / `main/model_data.h`: modelo TFLite convertido para array C/C++.
- `main/hello_world_sine_model.tflite`: modelo em formato FlatBuffer TFLite.
- `diagram.json`: placa ESP32-S3 no Wokwi.
- `wokwi.toml`: configuracao para simular firmware ESP-IDF no Wokwi.
- `tools/generate_hello_model.py`: script usado para treinar/exportar novamente o modelo.

## Metricas do modelo gerado

- MAE: `0.006668`
- RMSE: `0.007952`
- Tamanho do modelo: `2288` bytes
- Iteracoes de treino: `592`

## Como compilar

Abra esta pasta no VS Code com a extensao ESP-IDF configurada e rode:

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

1. Abra a paleta de comandos: `Ctrl + Shift + P`.
2. Execute `Wokwi: Start Simulator`.
3. Tire print da tela com o Wokwi rodando e o monitor serial.

## Saida esperada no monitor serial

```text
TFLite Micro Hello World iniciado no ESP32-S3/Wokwi.
Modelo embutido: ... bytes | Tensor arena: 16384 bytes
Hello World TFLM | x= 0.000 rad | x_norm=-1.000 | y_pred= ... | sin(x)= ... | erro= ...
```
