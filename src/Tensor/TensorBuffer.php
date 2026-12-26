<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tensor;

use InvalidArgumentException;
use RuntimeException;

/**
 * Immutable typed tensor buffer backed by little-endian binary bytes.
 * Never exposes raw tensor bytes in `toMetadataArray()`.
 */
final readonly class TensorBuffer
{
    /**
     * @param list<int> $shape
     */
    public function __construct(
        public string $name,
        public TensorDType $dtype,
        public array $shape,
        public string $bytes,
    ) {
        if (trim($this->name) === '' || str_contains($this->name, "\0")) {
            throw new InvalidArgumentException('Tensor name must be a non-empty string without NUL bytes.');
        }
        if ($this->shape === []) {
            throw new InvalidArgumentException('Tensor shape must not be empty.');
        }

        $elements = 1;
        foreach ($this->shape as $dim) {
            if (!is_int($dim) || $dim < 1) {
                throw new InvalidArgumentException('Tensor shape dimensions must be positive integers.');
            }
            $elements *= $dim;
        }

        $expectedBytes = $elements * $this->dtype->byteWidth();
        if (strlen($this->bytes) !== $expectedBytes) {
            throw new InvalidArgumentException(
                sprintf('Tensor \'%s\' byte length mismatch (expected %d, got %d).', $this->name, $expectedBytes, strlen($this->bytes)),
            );
        }
    }

    /**
     * @param list<float|int> $values
     * @param list<int> $shape
     */
    public static function fromFloat32Array(string $name, array $values, array $shape): self
    {
        $packed = $values === [] ? '' : pack('g*', ...array_map('floatval', $values));

        return new self($name, TensorDType::Float32, $shape, $packed);
    }

    /**
     * @param list<int> $values
     * @param list<int> $shape
     */
    public static function fromInt32Array(string $name, array $values, array $shape): self
    {
        $packed = $values === [] ? '' : pack('l*', ...array_map('intval', $values));

        return new self($name, TensorDType::Int32, $shape, $packed);
    }

    /**
     * @param list<int> $shape
     */
    public static function fromUInt8Bytes(string $name, string $bytes, array $shape): self
    {
        return new self($name, TensorDType::UInt8, $shape, $bytes);
    }

    /**
     * @return list<float>
     */
    public function toFloat32Array(): array
    {
        if ($this->dtype !== TensorDType::Float32) {
            throw new RuntimeException("Tensor '{$this->name}' is {$this->dtype->value}, not f32.");
        }
        $unpacked = unpack('g*', $this->bytes);
        if ($unpacked === false) {
            throw new RuntimeException("Failed to unpack f32 tensor '{$this->name}'.");
        }

        return array_values(array_map('floatval', $unpacked));
    }

    /**
     * @return list<int>
     */
    public function toInt32Array(): array
    {
        if ($this->dtype !== TensorDType::Int32) {
            throw new RuntimeException("Tensor '{$this->name}' is {$this->dtype->value}, not i32.");
        }
        $unpacked = unpack('l*', $this->bytes);
        if ($unpacked === false) {
            throw new RuntimeException("Failed to unpack i32 tensor '{$this->name}'.");
        }

        return array_values(array_map('intval', $unpacked));
    }

    public function elementCount(): int
    {
        $count = 1;
        foreach ($this->shape as $dim) {
            $count *= $dim;
        }

        return $count;
    }

    public function byteLength(): int
    {
        return strlen($this->bytes);
    }

    /**
     * Safe summary metadata (never emits raw binary bytes).
     *
     * @return array{name: string, dtype: string, shape: list<int>, element_count: int, byte_length: int}
     */
    public function toMetadataArray(): array
    {
        return [
            'name' => $this->name,
            'dtype' => $this->dtype->value,
            'shape' => $this->shape,
            'element_count' => $this->elementCount(),
            'byte_length' => $this->byteLength(),
        ];
    }
}
