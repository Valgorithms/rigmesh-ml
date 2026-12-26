<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tensor;

enum TensorDType: string
{
    case Float32 = 'f32';
    case Float16 = 'f16';
    case Int32 = 'i32';
    case Int64 = 'i64';
    case UInt8 = 'u8';

    public function byteWidth(): int
    {
        return match ($this) {
            self::Float32, self::Int32 => 4,
            self::Float16 => 2,
            self::Int64 => 8,
            self::UInt8 => 1,
        };
    }
}
