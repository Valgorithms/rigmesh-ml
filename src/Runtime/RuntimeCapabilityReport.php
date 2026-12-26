<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use Valgorithms\Rigmesh\Protocol\Enum\Provenance;

/**
 * Snapshot of discovered ML execution runtimes and devices (`rigmesh.ml.runtimes.v1`).
 */
final readonly class RuntimeCapabilityReport
{
    public const string SCHEMA = 'rigmesh.ml.runtimes.v1';

    /**
     * @param array<string, array{available: bool, version: ?string, devices: list<array<string, mixed>>}> $runtimes
     */
    public function __construct(
        public string $osEnv,
        public bool $pythonAvailable,
        public ?string $pythonVersion,
        public array $runtimes,
        public string $provenance = Provenance::Measured->value,
    ) {
    }

    public function supportsRuntime(string $name): bool
    {
        return ($this->runtimes[$name]['available'] ?? false) === true;
    }

    /**
     * @param array<string, mixed> $data
     */
    public static function fromArray(array $data): self
    {
        /** @var array<string, array{available: bool, version: ?string, devices: list<array<string, mixed>>}> $runtimes */
        $runtimes = [];
        if (isset($data['runtimes']) && is_array($data['runtimes'])) {
            foreach ($data['runtimes'] as $name => $info) {
                if (!is_string($name) || !is_array($info)) {
                    continue;
                }
                /** @var list<array<string, mixed>> $devices */
                $devices = isset($info['devices']) && is_array($info['devices']) ? array_values($info['devices']) : [];
                $runtimes[$name] = [
                    'available' => (bool) ($info['available'] ?? false),
                    'version' => isset($info['version']) && is_string($info['version']) ? $info['version'] : null,
                    'devices' => $devices,
                ];
            }
        }

        return new self(
            osEnv: isset($data['os_env']) && is_string($data['os_env']) ? $data['os_env'] : 'unknown',
            pythonAvailable: (bool) ($data['python_available'] ?? false),
            pythonVersion: isset($data['python_version']) && is_string($data['python_version']) ? $data['python_version'] : null,
            runtimes: $runtimes,
            provenance: isset($data['provenance']) && is_string($data['provenance']) ? $data['provenance'] : Provenance::Measured->value,
        );
    }

    /**
     * @return array<string, mixed>
     */
    public function toArray(): array
    {
        return [
            'schema' => self::SCHEMA,
            'os_env' => $this->osEnv,
            'python_available' => $this->pythonAvailable,
            'python_version' => $this->pythonVersion,
            'runtimes' => $this->runtimes,
            'provenance' => $this->provenance,
        ];
    }
}
