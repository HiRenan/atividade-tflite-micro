#include <algorithm>
#include <cstdio>
#include <cstdint>

#include "driver/gpio.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "dht.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

namespace {
constexpr gpio_num_t kDhtGpio = GPIO_NUM_4;
constexpr dht_sensor_type_t kDhtType = DHT_TYPE_AM2301;  // DHT22/AM2302/AM2301
constexpr int kTensorArenaSize = 16 * 1024;

const char* kLabels[] = {"FRIO_SECO", "CONFORTAVEL", "QUENTE_UMIDO"};

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

float clamp01(float value) {
  if (value < 0.0f) return 0.0f;
  if (value > 1.0f) return 1.0f;
  return value;
}

bool setup_tflite() {
  tflite::InitializeTarget();

  model = tflite::GetModel(g_dht22_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("ERRO: schema do modelo = %lu, schema suportado = %lu\n",
           static_cast<unsigned long>(model->version()),
           static_cast<unsigned long>(TFLITE_SCHEMA_VERSION));
    return false;
  }

  static tflite::MicroMutableOpResolver<1> resolver;
  if (resolver.AddFullyConnected() != kTfLiteOk) {
    printf("ERRO: nao foi possivel registrar FULLY_CONNECTED\n");
    return false;
  }

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    printf("ERRO: AllocateTensors() falhou. Aumente kTensorArenaSize.\n");
    return false;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input->type != kTfLiteFloat32 || output->type != kTfLiteFloat32) {
    printf("ERRO: este projeto espera modelo float32.\n");
    return false;
  }

  printf("Aplicacao extra iniciada: DHT22 + TFLite Micro no ESP32-S3/Wokwi.\n");
  printf("Modelo embutido: %u bytes | Tensor arena: %d bytes | GPIO DHT22: %d\n",
         g_dht22_model_data_len, kTensorArenaSize, static_cast<int>(kDhtGpio));
  printf("Classes: 0=%s, 1=%s, 2=%s\n", kLabels[0], kLabels[1], kLabels[2]);
  return true;
}

int argmax3(const float* values) {
  int best_index = 0;
  float best_value = values[0];
  for (int i = 1; i < 3; ++i) {
    if (values[i] > best_value) {
      best_value = values[i];
      best_index = i;
    }
  }
  return best_index;
}

void run_sensor_inference_once() {
  float humidity = 0.0f;
  float temperature = 0.0f;
  const esp_err_t err = dht_read_float_data(kDhtType, kDhtGpio, &humidity, &temperature);
  if (err != ESP_OK) {
    printf("Falha ao ler DHT22 no GPIO %d: %s\n", static_cast<int>(kDhtGpio), esp_err_to_name(err));
    return;
  }

  const float temp_norm = clamp01((temperature - 10.0f) / 30.0f);
  const float humidity_norm = clamp01(humidity / 100.0f);

  input->data.f[0] = temp_norm;
  input->data.f[1] = humidity_norm;

  if (interpreter->Invoke() != kTfLiteOk) {
    printf("Invoke falhou para temperatura=%.2f e umidade=%.2f\n", temperature, humidity);
    return;
  }

  const float* logits = output->data.f;
  const int classe = argmax3(logits);

  printf("DHT22 + TFLM | temp=%5.2f C | umidade=%5.2f %% | norm=[%.3f, %.3f] | logits=[%+.3f, %+.3f, %+.3f] | classe=%s\n",
         temperature, humidity, temp_norm, humidity_norm,
         logits[0], logits[1], logits[2], kLabels[classe]);
}
}  // namespace

extern "C" void app_main(void) {
  if (!setup_tflite()) {
    printf("Falha na inicializacao do TensorFlow Lite Micro.\n");
    return;
  }

  while (true) {
    run_sensor_inference_once();
    vTaskDelay(pdMS_TO_TICKS(2000));
  }
}
