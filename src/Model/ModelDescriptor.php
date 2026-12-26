<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Model;

use InvalidArgumentException;

/**
 * Validated descriptor for an ML model artifact (`rigmesh.ml.model.v1`).
 */
final readonly class ModelDescriptor
{
    public const string SCHEMA = 'rigmesh.ml.model.v1';

    private const string ID_PATTERN = '/^[a-z0-9][a-z0-9._:-]{0,95}$/D';
    private const string SHA256_PATTERN = '/^[0-9a-f]{64}$/D';

    /** @var list<string> */
    public const array TASKS = [
        'classification',
        'embedding',
        'audio_denoise',
        'vision_detect',
        'optical_audio',
        'generic',
    ];

    /**
     * @param list<array<string, mixed>> $inputSpecs
     * @param list<array<string, mixed>> $outputSpecs
     * @param list<string> $preferredRuntimes
     */
    public function __construct(
        public string $id,
        public string $version,
        public ModelFormat $format,
        public string $relativePath,
        public string $sha256,
        public int $sizeBytes,
        public string $task = 'generic',
        public array $inputSpecs = [],
        public array $outputSpecs = [],
        public array $preferredRuntimes = [],
        public string $provenance = 'measured',
    ) {
        if (preg_match(self::ID_PATTERN, $this->id) !== 1) {
            throw new InvalidArgumentException("Invalid model ID: '{$this->id}'.");
        }
        if (trim($this->version) === '') {
            throw new InvalidArgumentException('Model version must not be empty.');
        }
        if (trim($this->relativePath) === '' || str_contains($this->relativePath, "\0")) {
            throw new InvalidArgumentException('Model relativePath must be a non-empty string without NUL bytes.');
        }
        if (preg_match(self::SHA256_PATTERN, $this->sha256) !== 1) {
            throw new InvalidArgumentException('Model sha256 must be 64 lowercase hex characters.');
        }
        if ($this->sizeBytes < 0) {
            throw new InvalidArgumentException('Model sizeBytes must be >= 0.');
        }
        if (!in_array($this->task, self::TASKS, true)) {
            throw new InvalidArgumentException("Unsupported model task: '{$this->task}'.");
        }
        foreach ($this->preferredRuntimes as $rt) {
            if (!is_string($rt) || trim($rt) === '') {
                throw new InvalidArgumentException('preferredRuntimes entries must be non-empty strings.');
            }
        }
    }

    /**
     * @param array<string, mixed> $data
     */
    public static function fromArray(array $data): self
    {
        $formatRaw = isset($data['format']) && is_string($data['format']) ? $data['format'] : '';
        $format = ModelFormat::tryFrom($formatRaw);
        if ($format === null) {
            throw new InvalidArgumentException("Unsupported model format: '{$formatRaw}'.");
        }

        $preferred = [];
        if (isset($data['preferred_runtimes']) && is_array($data['preferred_runtimes'])) {
            foreach ($data['preferred_runtimes'] as $rt) {
                if (is_string($rt) && $rt !== '') {
                    $preferred[] = $rt;
                }
            }
        }

        /** @var list<array<string, mixed>> $inputSpecs */
        $inputSpecs = isset($data['input_specs']) && is_array($data['input_specs']) ? array_values($data['input_specs']) : [];
        /** @var list<array<string, mixed>> $outputSpecs */
        $outputSpecs = isset($data['output_specs']) && is_array($data['output_specs']) ? array_values($data['output_specs']) : [];

        return new self(
            id: isset($data['id']) && is_string($data['id']) ? $data['id'] : '',
            version: isset($data['version']) && is_string($data['version']) ? $data['version'] : '1.0.0',
            format: $format,
            relativePath: isset($data['relative_path']) && is_string($data['relative_path']) ? $data['relative_path'] : '',
            sha256: isset($data['sha256']) && is_string($data['sha256']) ? strtolower($data['sha256']) : '',
            sizeBytes: isset($data['size_bytes']) ? (int) $data['size_bytes'] : 0,
            task: isset($data['task']) && is_string($data['task']) ? $data['task'] : 'generic',
            inputSpecs: $inputSpecs,
            outputSpecs: $outputSpecs,
            preferredRuntimes: $preferred,
            provenance: isset($data['provenance']) && is_string($data['provenance']) ? $data['provenance'] : 'measured',
        );
    }

    /**
     * @return array<string, mixed>
     */
    public function toArray(): array
    {
        return [
            'schema' => self::SCHEMA,
            'id' => $this->id,
            'version' => $this->version,
            'format' => $this->format->value,
            'relative_path' => $this->relativePath,
            'sha256' => $this->sha256,
            'size_bytes' => $this->sizeBytes,
            'task' => $this->task,
            'input_specs' => $this->inputSpecs,
            'output_specs' => $this->outputSpecs,
            'preferred_runtimes' => $this->preferredRuntimes,
            'provenance' => $this->provenance,
        ];
    }
}
