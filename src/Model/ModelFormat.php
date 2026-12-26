<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Model;

enum ModelFormat: string
{
    case Onnx = 'onnx';
    case OpenVinoIr = 'openvino_ir';
    case SafeTensors = 'safetensors';
    case TfLite = 'tflite';
    case Gguf = 'gguf';
    case JsonLinear = 'json_linear';
    case PyTorchPickle = 'pytorch_pickle';

    public function isUnsafePickle(): bool
    {
        return $this === self::PyTorchPickle;
    }
}
