<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use InvalidArgumentException;
use PHPUnit\Framework\TestCase;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Protocol\Privacy\PrivacySanitizer;

final class MlPolicyTest extends TestCase
{
    /** @var list<string> */
    private array $tempDirs = [];

    protected function tearDown(): void
    {
        foreach ($this->tempDirs as $dir) {
            foreach (glob($dir . DIRECTORY_SEPARATOR . '*') ?: [] as $f) {
                @unlink($f);
            }
            @rmdir($dir);
        }
        $this->tempDirs = [];
    }

    public function testDefaultPolicyDeniesPickleAndRequiresSha256(): void
    {
        $policy = MlPolicy::default();
        self::assertTrue($policy->requireSha256Verification);
        self::assertFalse($policy->allowUntrustedPickleFormats);
        self::assertFalse($policy->allowRemoteInference);

        $pickle = new ModelDescriptor(
            id: 'unsafe-pt',
            version: '1.0.0',
            format: ModelFormat::PyTorchPickle,
            relativePath: 'model.pt',
            sha256: str_repeat('a', 64),
            sizeBytes: 0,
        );

        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('Unsafe pickle');
        $policy->assertModelAllowed($pickle);
    }

    public function testJailedPolicyEnforcesPathConfinementAndRedactsRoot(): void
    {
        $root = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-pol-' . bin2hex(random_bytes(5));
        mkdir($root, 0700, true);
        $this->tempDirs[] = $root;
        $modelPath = $root . DIRECTORY_SEPARATOR . 'tiny.json';
        file_put_contents($modelPath, '{}');

        $policy = MlPolicy::jailed($root);
        self::assertSame(realpath($modelPath), $policy->resolveModelPath('tiny.json', true));
        self::assertSame(PrivacySanitizer::REDACTED, $policy->toSanitizedArray()['model_root_dir']);

        $this->expectException(InvalidArgumentException::class);
        $policy->resolveModelPath('../escape.json', false);
    }

    public function testRuntimeAndTensorAndBatchCaps(): void
    {
        $policy = new MlPolicy(
            maxTensorBytes: 1024,
            maxBatchSize: 4,
            allowedRuntimes: ['openvino', 'python_stdlib'],
        );

        $policy->assertRuntimeAllowed('openvino');
        $policy->assertTensorBytesAllowed(1024);
        $policy->assertBatchSizeAllowed(4);

        $this->expectException(RuntimeException::class);
        $policy->assertRuntimeAllowed('torch');
    }

    public function testBatchCapThrows(): void
    {
        $policy = new MlPolicy(maxBatchSize: 2);
        $this->expectException(RuntimeException::class);
        $policy->assertBatchSizeAllowed(3);
    }
}
