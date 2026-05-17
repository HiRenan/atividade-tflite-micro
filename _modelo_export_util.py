#!/usr/bin/env python3
"""Utility to regenerate the two models in this activity bundle.

Usage:
  python _modelo_export_util.py hello hello_world_tflm_wokwi
  python _modelo_export_util.py dht22 extra_dht22_comfort_tflm

Dependencies:
  pip install numpy scikit-learn flatbuffers tflite ai-edge-litert
"""
import math, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score
import flatbuffers
import tflite

def create_uoffset_vector(builder, start_func, values):
    start_func(builder, len(values))
    for v in reversed(values): builder.PrependUOffsetTRelative(v)
    return builder.EndVector()
def create_int_vector(builder, start_func, values):
    start_func(builder, len(values))
    for v in reversed(values): builder.PrependInt32(int(v))
    return builder.EndVector()
def create_bytes_vector(builder, data):
    tflite.BufferStartDataVector(builder, len(data))
    for b in reversed(data): builder.PrependUint8(int(b))
    return builder.EndVector()
def create_buffer(builder, data_bytes=None):
    data_vec = create_bytes_vector(builder, data_bytes) if data_bytes else None
    tflite.BufferStart(builder)
    if data_vec: tflite.BufferAddData(builder, data_vec)
    return tflite.BufferEnd(builder)
def create_shape_vector(builder, shape):
    tflite.TensorStartShapeVector(builder, len(shape))
    for dim in reversed(shape): builder.PrependInt32(int(dim))
    return builder.EndVector()
def create_tensor(builder, name, shape, tensor_type, buffer_index):
    name_off = builder.CreateString(name); shape_off = create_shape_vector(builder, shape)
    tflite.TensorStart(builder); tflite.TensorAddShape(builder, shape_off); tflite.TensorAddType(builder, tensor_type); tflite.TensorAddBuffer(builder, int(buffer_index)); tflite.TensorAddName(builder, name_off)
    return tflite.TensorEnd(builder)
def create_fc_options(builder, activation=tflite.ActivationFunctionType.NONE):
    tflite.FullyConnectedOptionsStart(builder); tflite.FullyConnectedOptionsAddFusedActivationFunction(builder, activation); tflite.FullyConnectedOptionsAddWeightsFormat(builder, tflite.FullyConnectedOptionsWeightsFormat.DEFAULT)
    return tflite.FullyConnectedOptionsEnd(builder)
def create_operator(builder, opcode_index, inputs, outputs, fc_options):
    inputs_vec = create_int_vector(builder, tflite.OperatorStartInputsVector, inputs); outputs_vec = create_int_vector(builder, tflite.OperatorStartOutputsVector, outputs)
    tflite.OperatorStart(builder); tflite.OperatorAddOpcodeIndex(builder, int(opcode_index)); tflite.OperatorAddInputs(builder, inputs_vec); tflite.OperatorAddOutputs(builder, outputs_vec); tflite.OperatorAddBuiltinOptionsType(builder, tflite.BuiltinOptions.FullyConnectedOptions); tflite.OperatorAddBuiltinOptions(builder, fc_options)
    return tflite.OperatorEnd(builder)
def float_bytes(arr): return np.asarray(arr, dtype='<f4').tobytes(order='C')
def build_fc_model(layers, input_shape, model_name, out_path):
    b = flatbuffers.Builder(4096)
    buffers = [create_buffer(b, b'')]
    for layer in layers:
        buffers.append(create_buffer(b, float_bytes(layer['weights']))); buffers.append(create_buffer(b, float_bytes(layer['bias'])))
    tensors = [create_tensor(b, 'input', input_shape, tflite.TensorType.FLOAT32, 0)]
    operators = []; op_input_index = 0
    for i, layer in enumerate(layers):
        weights = np.asarray(layer['weights'], dtype=np.float32); bias = np.asarray(layer['bias'], dtype=np.float32)
        out_features, in_features = weights.shape
        weight_tensor_index = len(tensors); tensors.append(create_tensor(b, f'fc{i+1}_weights', [out_features, in_features], tflite.TensorType.FLOAT32, 1 + 2*i))
        bias_tensor_index = len(tensors); tensors.append(create_tensor(b, f'fc{i+1}_bias', [out_features], tflite.TensorType.FLOAT32, 2 + 2*i))
        output_tensor_index = len(tensors); tensors.append(create_tensor(b, f'fc{i+1}_output', [1, out_features], tflite.TensorType.FLOAT32, 0))
        operators.append(create_operator(b, 0, [op_input_index, weight_tensor_index, bias_tensor_index], [output_tensor_index], create_fc_options(b, layer.get('activation', tflite.ActivationFunctionType.NONE))))
        op_input_index = output_tensor_index
    tflite.OperatorCodeStart(b); tflite.OperatorCodeAddBuiltinCode(b, tflite.BuiltinOperator.FULLY_CONNECTED); tflite.OperatorCodeAddVersion(b, 1); opcode = tflite.OperatorCodeEnd(b)
    opcodes_vec = create_uoffset_vector(b, tflite.ModelStartOperatorCodesVector, [opcode])
    tensors_vec = create_uoffset_vector(b, tflite.SubGraphStartTensorsVector, tensors)
    inputs_vec = create_int_vector(b, tflite.SubGraphStartInputsVector, [0])
    outputs_vec = create_int_vector(b, tflite.SubGraphStartOutputsVector, [op_input_index])
    operators_vec = create_uoffset_vector(b, tflite.SubGraphStartOperatorsVector, operators)
    name = b.CreateString(model_name + '_subgraph')
    tflite.SubGraphStart(b); tflite.SubGraphAddTensors(b, tensors_vec); tflite.SubGraphAddInputs(b, inputs_vec); tflite.SubGraphAddOutputs(b, outputs_vec); tflite.SubGraphAddOperators(b, operators_vec); tflite.SubGraphAddName(b, name); subgraph = tflite.SubGraphEnd(b)
    subgraphs_vec = create_uoffset_vector(b, tflite.ModelStartSubgraphsVector, [subgraph]); buffers_vec = create_uoffset_vector(b, tflite.ModelStartBuffersVector, buffers); desc = b.CreateString(model_name)
    tflite.ModelStart(b); tflite.ModelAddVersion(b, 3); tflite.ModelAddOperatorCodes(b, opcodes_vec); tflite.ModelAddSubgraphs(b, subgraphs_vec); tflite.ModelAddDescription(b, desc); tflite.ModelAddBuffers(b, buffers_vec); model = tflite.ModelEnd(b)
    b.Finish(model, file_identifier=b'TFL3'); data = bytes(b.Output()); Path(out_path).write_bytes(data); return data
def c_array(data, symbol, header_name):
    lines = [f'#include "{header_name}"', '', f'alignas(16) const unsigned char {symbol}[] = {{']
    for i in range(0, len(data), 12): lines.append('  ' + ', '.join(f'0x{b:02x}' for b in data[i:i+12]) + ',')
    lines += ['};', f'const unsigned int {symbol}_len = {len(data)};', '']
    return '\n'.join(lines)
def hello(root):
    root = Path(root); rng = np.random.default_rng(42)
    x_raw = rng.uniform(0, 2*np.pi, size=(1600,1)).astype(np.float32); x_norm = (x_raw / np.pi - 1.0).astype(np.float32); y = np.sin(x_raw[:,0]).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); model = MLPRegressor(hidden_layer_sizes=(16,16), activation='relu', solver='adam', learning_rate_init=0.01, max_iter=1800, random_state=42, tol=1e-7, n_iter_no_change=100); model.fit(x_norm, y)
    layers=[]
    for i,(coef,intercept) in enumerate(zip(model.coefs_,model.intercepts_)):
        layers.append({'weights': coef.T.astype(np.float32), 'bias': intercept.astype(np.float32), 'activation': tflite.ActivationFunctionType.RELU if i < len(model.coefs_)-1 else tflite.ActivationFunctionType.NONE})
    data=build_fc_model(layers,[1,1],'hello_world_sine_regression_float32', root/'main'/'hello_world_sine_model.tflite')
    (root/'main'/'model_data.cc').write_text(c_array(data,'g_hello_world_model_data','model_data.h'))
    print('Hello model regenerated:', len(data), 'bytes')
def dht22(root):
    root = Path(root); rng=np.random.default_rng(123); n=1500
    temp=rng.uniform(10,40,size=n).astype(np.float32); hum=rng.uniform(20,90,size=n).astype(np.float32)
    t=np.clip((temp-10)/30,0,1).astype(np.float32); h=np.clip(hum/100,0,1).astype(np.float32); X=np.column_stack([t,h]).astype(np.float32)
    score=0.65*t+0.35*h; y=np.where(score<0.35,0,np.where(score<0.70,1,2)); clf=LogisticRegression(max_iter=2000, random_state=123); clf.fit(X,y)
    data=build_fc_model([{'weights':clf.coef_.astype(np.float32),'bias':clf.intercept_.astype(np.float32),'activation':tflite.ActivationFunctionType.NONE}], [1,2], 'dht22_comfort_classifier_float32', root/'main'/'dht22_comfort_model.tflite')
    (root/'main'/'model_data.cc').write_text(c_array(data,'g_dht22_model_data','model_data.h'))
    (root/'dataset').mkdir(exist_ok=True); names=['FRIO_SECO','CONFORTAVEL','QUENTE_UMIDO']
    with (root/'dataset'/'dht22_comfort_dataset.csv').open('w') as f:
        f.write('temperature_c,humidity_percent,temp_norm,humidity_norm,score,label,label_name\n')
        for i in range(n): f.write(f'{temp[i]:.3f},{hum[i]:.3f},{t[i]:.6f},{h[i]:.6f},{score[i]:.6f},{int(y[i])},{names[int(y[i])]}\n')
    print('DHT22 model regenerated:', len(data), 'bytes, accuracy:', accuracy_score(y, clf.predict(X)))
if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('hello','dht22'):
        print(__doc__); raise SystemExit(2)
    {'hello': hello, 'dht22': dht22}[sys.argv[1]](sys.argv[2])
