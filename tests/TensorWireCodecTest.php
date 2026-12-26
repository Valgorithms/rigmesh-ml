<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use InvalidArgumentException;
use PHPUnit\Framework\TestCase;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;
use Valgorithms\Rigmesh\Ml\Tensor\TensorDType;
use Valgorithms\Rigmesh\Ml\Tensor\TensorWireCodec;

final class TensorWireCodecTest extends TestCase
{
    public function testRoundTripsMultipleDtypesAndOmitsRawBytesFromMetadata(): void
    {
        $f32 = TensorBuffer::fromFloat32Array('x', [1.5, -2.25, 0.0, 4.0], [2, 2]);
        $i32 = TensorBuffer::fromInt32Array('idx', [0, -7, 42], [3]);
        $u8 = TensorBuffer::fromUInt8Bytes('mask', "\x00\x01\xFF", [1, 3]);

        $meta = $f32->toMetadataArray();
        self::assertArrayNotHasKey('bytes', $meta);
        self::assertSame(4, $meta['element_count']);
        self::assertSame(16, $meta['byte_length']);

        $policy = MlPolicy::default();
        $packed = TensorWireCodec::pack([$f32, $i32, $u8], $policy);
        $unpacked = TensorWireCodec::unpack($packed['descriptors'], $packed['payload'], $policy);

        self::assertCount(3, $unpacked);
        self::assertEqualsWithDelta([1.5, -2.25, 0.0, 4.0], $unpacked[0]->toFloat32Array(), 1e-6);
        self::assertSame([0, -7, 42], $unpacked[1]->toInt32Array());
        self::assertSame(TensorDType::UInt8, $unpacked[2]->dtype);
        self::assertSame("\x00\x01\xFF", $unpacked[2]->bytes);
    }

    public function testRejectsShapeByteMismatch(): void
    {
        $this->expectException(InvalidArgumentException::class);
        new TensorBuffer('bad', TensorDType::Float32, [2, 2], '1234');
    }

    public function testEnforcesMaxTensorBytesPolicy(): void
    {
        $t = TensorBuffer::fromFloat32Array('big', [1.0, 2.0, 3.0, 4.0], [4]);
        $policy = new MlPolicy(maxTensorBytes: 8);

        $this->expectException(RuntimeException::class);
        TensorWireCodec::pack([$t], $policy);
    }
}
