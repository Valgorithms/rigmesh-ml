<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tensor;

use InvalidArgumentException;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

/**
 * Packs/unpacks multiple TensorBuffer instances into a single RM01 binary payload
 * paired with JSON offset/length descriptors.
 */
final class TensorWireCodec
{
    /**
     * @param list<TensorBuffer> $tensors
     * @return array{descriptors: list<array<string, mixed>>, payload: string}
     */
    public static function pack(array $tensors, MlPolicy $policy): array
    {
        $descriptors = [];
        $payload = '';
        $offset = 0;

        foreach ($tensors as $tensor) {
            $len = $tensor->byteLength();
            $policy->assertTensorBytesAllowed($offset + $len);
            $descriptors[] = [
                'name' => $tensor->name,
                'dtype' => $tensor->dtype->value,
                'shape' => $tensor->shape,
                'offset' => $offset,
                'length' => $len,
            ];
            $payload .= $tensor->bytes;
            $offset += $len;
        }

        return [
            'descriptors' => $descriptors,
            'payload' => $payload,
        ];
    }

    /**
     * @param list<array<string, mixed>> $descriptors
     * @return list<TensorBuffer>
     */
    public static function unpack(array $descriptors, string $payload, MlPolicy $policy): array
    {
        $payloadLen = strlen($payload);
        $policy->assertTensorBytesAllowed($payloadLen);

        $out = [];
        foreach ($descriptors as $desc) {
            if (!is_array($desc)) {
                throw new InvalidArgumentException('Tensor descriptor must be an object/array.');
            }
            $name = isset($desc['name']) && is_string($desc['name']) ? $desc['name'] : '';
            $dtypeRaw = isset($desc['dtype']) && is_string($desc['dtype']) ? $desc['dtype'] : '';
            $dtype = TensorDType::tryFrom($dtypeRaw);
            if ($dtype === null) {
                throw new InvalidArgumentException("Unsupported tensor dtype: '{$dtypeRaw}'.");
            }
            $shapeRaw = $desc['shape'] ?? null;
            if (!is_array($shapeRaw) || $shapeRaw === []) {
                throw new InvalidArgumentException("Tensor '{$name}' requires non-empty shape.");
            }
            $shape = array_values(array_map('intval', $shapeRaw));

            $offset = isset($desc['offset']) && is_int($desc['offset']) ? $desc['offset'] : -1;
            $length = isset($desc['length']) && is_int($desc['length']) ? $desc['length'] : -1;
            if ($offset < 0 || $length < 0 || ($offset + $length) > $payloadLen) {
                throw new RuntimeException("Tensor '{$name}' offset/length exceeds payload bounds.");
            }

            $out[] = new TensorBuffer($name, $dtype, $shape, substr($payload, $offset, $length));
        }

        return $out;
    }
}
