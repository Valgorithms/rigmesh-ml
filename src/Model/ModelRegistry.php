<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Model;

use JsonException;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

/**
 * In-memory and JSON-manifest-backed ML model registry with SHA-256 integrity checks.
 */
final class ModelRegistry
{
    public const string MANIFEST_SCHEMA = 'rigmesh.ml.manifest.v1';

    /** @var array<string, ModelDescriptor> */
    private array $models = [];

    public function register(ModelDescriptor $model): void
    {
        $this->models[$model->id] = $model;
    }

    public function get(string $id): ?ModelDescriptor
    {
        return $this->models[$id] ?? null;
    }

    /**
     * @return list<ModelDescriptor>
     */
    public function list(): array
    {
        return array_values($this->models);
    }

    /**
     * @return list<array<string, mixed>>
     */
    public function listArrays(): array
    {
        return array_map(static fn (ModelDescriptor $m): array => $m->toArray(), $this->list());
    }

    public function loadManifest(string $manifestPath): void
    {
        if (is_link($manifestPath) || !is_file($manifestPath)) {
            throw new RuntimeException('Model manifest file does not exist or is a symlink.');
        }

        $raw = (string) file_get_contents($manifestPath);
        try {
            $decoded = json_decode($raw, true, 64, JSON_THROW_ON_ERROR);
        } catch (JsonException $e) {
            throw new RuntimeException('Invalid model manifest JSON: ' . $e->getMessage(), 0, $e);
        }

        if (!is_array($decoded) || !isset($decoded['models']) || !is_array($decoded['models'])) {
            throw new RuntimeException('Model manifest must contain a models array.');
        }

        foreach ($decoded['models'] as $entry) {
            if (is_array($entry)) {
                $this->register(ModelDescriptor::fromArray($entry));
            }
        }
    }

    public function saveManifest(string $manifestPath): void
    {
        if (is_link($manifestPath)) {
            throw new RuntimeException('Refusing symlinked manifest target path.');
        }

        $dir = dirname($manifestPath);
        if (!is_dir($dir) && !@mkdir($dir, 0700, true) && !is_dir($dir)) {
            throw new RuntimeException('Unable to create manifest parent directory.');
        }

        $payload = json_encode([
            'schema' => self::MANIFEST_SCHEMA,
            'models' => $this->listArrays(),
        ], JSON_THROW_ON_ERROR | JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES) . "\n";

        $tmp = $manifestPath . '.tmp.' . bin2hex(random_bytes(4));
        if (file_put_contents($tmp, $payload, LOCK_EX) === false) {
            @unlink($tmp);
            throw new RuntimeException('Failed to write temporary model manifest.');
        }

        if (!@rename($tmp, $manifestPath)) {
            @unlink($manifestPath);
            if (!@rename($tmp, $manifestPath)) {
                @unlink($tmp);
                throw new RuntimeException('Failed to atomically move model manifest into place.');
            }
        }
    }

    /**
     * Resolve, policy-check, and verify SHA-256 + size of a registered model file.
     *
     * @return array{model_id: string, verified: bool, sha256: string, size_bytes: int, resolved_path: string}
     */
    public function verifyModelFile(string $modelId, MlPolicy $policy): array
    {
        $model = $this->models[$modelId] ?? null;
        if ($model === null) {
            throw new RuntimeException("Unknown model ID: '{$modelId}'.");
        }

        $policy->assertModelAllowed($model);
        $resolved = $policy->resolveModelPath($model->relativePath, true);

        $size = filesize($resolved);
        if ($size === false) {
            throw new RuntimeException("Unable to stat model file for '{$modelId}'.");
        }
        if ($model->sizeBytes > 0 && $size !== $model->sizeBytes) {
            throw new RuntimeException("Model '{$modelId}' size mismatch (expected {$model->sizeBytes}, got {$size}).");
        }

        $actualSha = hash_file('sha256', $resolved);
        if ($actualSha === false) {
            throw new RuntimeException("Unable to hash model file for '{$modelId}'.");
        }

        $actualSha = strtolower($actualSha);
        if ($policy->requireSha256Verification && !hash_equals($model->sha256, $actualSha)) {
            throw new RuntimeException("Model '{$modelId}' SHA-256 verification failed.");
        }

        return [
            'model_id' => $model->id,
            'verified' => hash_equals($model->sha256, $actualSha),
            'sha256' => $actualSha,
            'size_bytes' => $size,
            'resolved_path' => $resolved,
        ];
    }
}
