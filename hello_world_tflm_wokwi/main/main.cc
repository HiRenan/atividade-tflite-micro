#include <cmath>
#include <cstdio>
#include <cstdint>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kXRange = 2.0f * kPi;
constexpr int kInferencesPerCycle = 40;
constexpr int kTensorArenaSize = 16 * 1024;

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
int inference_count = 0;

bool setup_tflite() {
  tflite::InitializeTarget();

  model = tflite::GetModel(g_hello_world_model_data);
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

  printf("TFLite Micro Hello World iniciado no ESP32-S3/Wokwi.\n");
  printf("Modelo embutido: %u bytes | Tensor arena: %d bytes\n", g_hello_world_model_data_len, kTensorArenaSize);
  printf("Entrada do modelo: x normalizado em [-1, 1]; saida: aproximacao de seno.\n");
  return true;
}

void run_inference_once() {
  const float position = static_cast<float>(inference_count) / static_cast<float>(kInferencesPerCycle);
  const float x = position * kXRange;
  const float x_norm = (x / kPi) - 1.0f;

  input->data.f[0] = x_norm;

  if (interpreter->Invoke() != kTfLiteOk) {
    printf("Invoke falhou em x=%.3f\n", x);
    return;
  }

  const float y_pred = output->data.f[0];
  const float y_real = sinf(x);
  const float error = y_pred - y_real;

  printf("Hello World TFLM | x=%6.3f rad | x_norm=%6.3f | y_pred=%7.4f | sin(x)=%7.4f | erro=%+7.4f\n",
         x, x_norm, y_pred, y_real, error);

  inference_count++;
  if (inference_count >= kInferencesPerCycle) {
    inference_count = 0;
  }
}
}  // namespace

extern "C" void app_main(void) {
  if (!setup_tflite()) {
    printf("Falha na inicializacao do TensorFlow Lite Micro.\n");
    return;
  }

  while (true) {
    run_inference_once();
    vTaskDelay(pdMS_TO_TICKS(500));
  }
}
