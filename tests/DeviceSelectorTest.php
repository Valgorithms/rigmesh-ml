<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use PHPUnit\Framework\TestCase;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Runtime\DeviceSelector;
use Valgorithms\Rigmesh\Ml\Runtime\RuntimeCapabilityReport;

final class DeviceSelectorTest extends TestCase
{
    public function testPrefersNpuOverDgpuIgpuCpu(): void
    {
        $caps = new RuntimeCapabilityReport('windows', true, '3.13.1', [
            'openvino' => [
                'available' => true,
                'version' => '2026.0',
                'devices' => [
                    ['id' => 'CPU.0', 'kind' => 'cpu'],
                    ['id' => 'GPU.0', 'kind' => 'igpu'],
                    ['id' => 'GPU.1', 'kind' => 'dgpu'],
                    ['id' => 'NPU.0', 'kind' => 'npu'],
                ],
            ],
            'python_stdlib' => [
                'available' => true,
                'version' => '3.13.1',
                'devices' => [['id' => 'CPU.0', 'kind' => 'cpu']],
            ],
        ]);

        $model = new ModelDescriptor('m', '1.0', ModelFormat::Onnx, 'm.onnx', str_repeat('a', 64), 0);
        $pick = DeviceSelector::select($model, $caps, MlPolicy::default());
        self::assertSame('openvino', $pick['runtime']);
        self::assertSame('NPU.0', $pick['device']);
    }

    public function testFallsBackToPhpCpuForJsonLinearWhenPolicyBlocksPython(): void
    {
        $caps = new RuntimeCapabilityReport('windows', true, '3.13.1', [
            'python_stdlib' => [
                'available' => true,
                'version' => '3.13.1',
                'devices' => [['id' => 'CPU.0', 'kind' => 'cpu']],
            ],
        ]);
        $model = new ModelDescriptor('lin', '1.0', ModelFormat::JsonLinear, 'lin.json', str_repeat('a', 64), 0);
        $policy = new MlPolicy(allowedRuntimes: ['php_cpu']);

        $pick = DeviceSelector::select($model, $caps, $policy);
        self::assertSame('php_cpu', $pick['runtime']);
        self::assertSame('fallback_php_linear', $pick['reason']);
    }

    public function testThrowsWhenExplicitPreferredRuntimeDeniedByPolicy(): void
    {
        $caps = new RuntimeCapabilityReport('windows', true, '3.13.1', [
            'python_stdlib' => [
                'available' => true,
                'version' => '3.13.1',
                'devices' => [['id' => 'CPU.0', 'kind' => 'cpu']],
            ],
        ]);
        $model = new ModelDescriptor('lin', '1.0', ModelFormat::JsonLinear, 'lin.json', str_repeat('a', 64), 0);
        $policy = new MlPolicy(allowedRuntimes: ['openvino']);

        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('not allowlisted');
        DeviceSelector::select($model, $caps, $policy, preferredRuntime: 'python_stdlib');
    }
}
