<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

/**
 * Deterministic runtime/device selector preferring NPU > dGPU > iGPU > CPU
 * while honoring MlPolicy runtime allowlists and explicit overrides.
 */
final class DeviceSelector
{
    /** @var array<string, int> */
    private const array KIND_RANK = [
        'npu' => 4,
        'dgpu' => 3,
        'igpu' => 2,
        'cpu' => 1,
    ];

    /**
     * @return array{runtime: string, device: string, reason: string}
     */
    public static function select(
        ModelDescriptor $model,
        RuntimeCapabilityReport $caps,
        MlPolicy $policy,
        ?string $preferredRuntime = null,
        ?string $preferredDevice = null,
    ): array {
        $candidates = [];
        if ($preferredRuntime !== null && $preferredRuntime !== '') {
            $candidates[] = $preferredRuntime;
        }
        foreach ($model->preferredRuntimes as $rt) {
            if (!in_array($rt, $candidates, true)) {
                $candidates[] = $rt;
            }
        }
        foreach (['openvino', 'onnxruntime', 'torch', 'python_stdlib'] as $rt) {
            if (!in_array($rt, $candidates, true)) {
                $candidates[] = $rt;
            }
        }
        if ($model->format === ModelFormat::JsonLinear && !in_array('php_cpu', $candidates, true)) {
            $candidates[] = 'php_cpu';
        }

        $rejectedByPolicy = [];
        foreach ($candidates as $runtime) {
            if ($runtime === 'php_cpu') {
                if ($model->format !== ModelFormat::JsonLinear) {
                    continue;
                }
                if ($policy->allowedRuntimes !== [] && !in_array('php_cpu', $policy->allowedRuntimes, true)) {
                    $rejectedByPolicy[] = 'php_cpu';
                    continue;
                }

                return [
                    'runtime' => 'php_cpu',
                    'device' => $preferredDevice ?? 'CPU.0',
                    'reason' => $preferredRuntime === 'php_cpu' ? 'explicit_preference' : 'fallback_php_linear',
                ];
            }

            if (!$caps->supportsRuntime($runtime)) {
                continue;
            }
            if (!self::runtimeSupportsFormat($runtime, $model->format)) {
                continue;
            }
            if ($policy->allowedRuntimes !== [] && !in_array($runtime, $policy->allowedRuntimes, true)) {
                $rejectedByPolicy[] = $runtime;
                continue;
            }

            $devices = $caps->runtimes[$runtime]['devices'] ?? [];
            $deviceId = self::pickBestDevice($devices, $preferredDevice);

            return [
                'runtime' => $runtime,
                'device' => $deviceId,
                'reason' => $preferredRuntime === $runtime ? 'explicit_preference' : 'capability_rank',
            ];
        }

        if ($preferredRuntime !== null && in_array($preferredRuntime, $rejectedByPolicy, true)) {
            $policy->assertRuntimeAllowed($preferredRuntime);
        }

        throw new RuntimeException(
            sprintf(
                "No compatible allowed ML runtime found for model '%s' (format=%s).",
                $model->id,
                $model->format->value,
            ),
        );
    }

    private static function runtimeSupportsFormat(string $runtime, ModelFormat $format): bool
    {
        return match ($runtime) {
            'python_stdlib' => $format === ModelFormat::JsonLinear,
            'openvino' => in_array($format, [ModelFormat::OpenVinoIr, ModelFormat::Onnx], true),
            'onnxruntime' => $format === ModelFormat::Onnx,
            'torch' => in_array($format, [ModelFormat::SafeTensors, ModelFormat::PyTorchPickle], true),
            default => false,
        };
    }

    /**
     * @param list<array<string, mixed>> $devices
     */
    private static function pickBestDevice(array $devices, ?string $preferredDevice): string
    {
        if ($preferredDevice !== null && $preferredDevice !== '') {
            foreach ($devices as $dev) {
                if (($dev['id'] ?? null) === $preferredDevice) {
                    return $preferredDevice;
                }
            }
        }

        $bestId = 'CPU.0';
        $bestRank = -1;
        foreach ($devices as $dev) {
            $id = isset($dev['id']) && is_string($dev['id']) ? $dev['id'] : 'CPU.0';
            $kind = isset($dev['kind']) && is_string($dev['kind']) ? strtolower($dev['kind']) : 'cpu';
            $rank = self::KIND_RANK[$kind] ?? 0;
            if ($rank > $bestRank) {
                $bestRank = $rank;
                $bestId = $id;
            }
        }

        return $bestId;
    }
}
