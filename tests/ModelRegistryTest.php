<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use PHPUnit\Framework\TestCase;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Model\ModelRegistry;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

final class ModelRegistryTest extends TestCase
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

    public function testRegistersSavesLoadsAndVerifiesModelSha256(): void
    {
        $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-reg-' . bin2hex(random_bytes(5));
        mkdir($dir, 0700, true);
        $this->tempDirs[] = $dir;

        $content = '{"layers":[]}';
        $file = $dir . DIRECTORY_SEPARATOR . 'm.json';
        file_put_contents($file, $content);
        $sha = hash('sha256', $content);

        $reg = new ModelRegistry();
        $reg->register(new ModelDescriptor(
            id: 'tiny-mlp',
            version: '0.1.0',
            format: ModelFormat::JsonLinear,
            relativePath: 'm.json',
            sha256: $sha,
            sizeBytes: strlen($content),
            task: 'classification',
            preferredRuntimes: ['python_stdlib', 'php_cpu'],
        ));

        $manifest = $dir . DIRECTORY_SEPARATOR . 'manifest.json';
        $reg->saveManifest($manifest);

        $reloaded = new ModelRegistry();
        $reloaded->loadManifest($manifest);
        $verified = $reloaded->verifyModelFile('tiny-mlp', MlPolicy::jailed($dir));

        self::assertTrue($verified['verified']);
        self::assertSame($sha, $verified['sha256']);
        self::assertSame(strlen($content), $verified['size_bytes']);
    }

    public function testRejectsTamperedSha256AndUnsafePickle(): void
    {
        $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-tamper-' . bin2hex(random_bytes(5));
        mkdir($dir, 0700, true);
        $this->tempDirs[] = $dir;

        $file = $dir . DIRECTORY_SEPARATOR . 'm.json';
        file_put_contents($file, '{"layers":[]}');

        $reg = new ModelRegistry();
        $reg->register(new ModelDescriptor(
            id: 'bad-sha',
            version: '1.0.0',
            format: ModelFormat::JsonLinear,
            relativePath: 'm.json',
            sha256: str_repeat('0', 64),
            sizeBytes: 0,
        ));
        $reg->register(new ModelDescriptor(
            id: 'pickle-model',
            version: '1.0.0',
            format: ModelFormat::PyTorchPickle,
            relativePath: 'm.json',
            sha256: hash_file('sha256', $file) ?: '',
            sizeBytes: 0,
        ));

        $policy = MlPolicy::jailed($dir);

        try {
            $reg->verifyModelFile('bad-sha', $policy);
            self::fail('Expected SHA-256 verification failure.');
        } catch (RuntimeException $e) {
            self::assertStringContainsString('SHA-256', $e->getMessage());
        }

        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('Unsafe pickle');
        $reg->verifyModelFile('pickle-model', $policy);
    }
}
