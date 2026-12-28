import { ChildProcess } from 'node:child_process'
import { chmod, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { makeTmpDataFolder, type TmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { AtomicCoreError } from '../../contracts/index.js'
import { ModelRegistry } from '../../models/index.js'
import type { ManagedProcess, SpawnSpec } from '../shared/index.js'
import { LlamacppRuntime } from './runtime.js'
import type { RuntimeSettings } from './runtime.js'

// This fixture tests ownership and argv, not socket availability or the inference engine.
vi.mock('../shared/index.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../shared/index.js')>()
  let port = 3500
  return { ...actual, randomFreePort: async () => ++port }
})

let data: TmpDataFolder
let runtime: LlamacppRuntime
let exe: string
let managed: string
const stopped: string[] = []
const launched: SpawnSpec[] = []
const fallback = vi.fn(async () => undefined)
const reported: unknown[] = []
let startupFailure: AtomicCoreError | undefined

const settings: RuntimeSettings = {
  config: {
    version_backend: 'b6325/macos-arm64',
    ctx_size: 2048,
    n_gpu_layers: 0,
    flash_attn: 'auto',
    cache_type_k: 'f16',
    cache_type_v: 'f16',
    chat_template: '',
    device: 'none',
    split_mode: 'layer',
    main_gpu: 0,
    threads: 0,
    threads_batch: 0,
    n_predict: 0,
    batch_size: 0,
    ubatch_size: 0,
    defrag_thold: 0.1,
    rope_scaling: 'none',
    rope_scale: 1,
    rope_freq_base: 0,
    rope_freq_scale: 1,
    ctx_shift: false,
    cont_batching: false,
    no_mmap: false,
    mlock: false,
    no_kv_offload: false,
    offload_mmproj: true,
    cpu_moe: false,
    n_cpu_moe: 0,
    override_tensor_buffer_t: '',
    fit: false,
    fit_ctx: '',
    fit_target: '',
    auto_unload: false,
    timeout: 600,
    llamacpp_env: '',
  },
  engine: { timeout: 600, llamacpp_env: '' },
}

function fakeProcess(spec: SpawnSpec): ManagedProcess {
  const child = new ChildProcess()
  const exit = { code: 0, signal: null }
  let finish!: (value: typeof exit) => void
  const exited = new Promise<typeof exit>((resolve) => {
    finish = resolve
  })
  return {
    child,
    pid: 10_000 + launched.length,
    exited,
    terminate: async () => {
      stopped.push(spec.exe)
      finish(exit)
      return exit
    },
    output: () => ({ stdout: '', stderr: '' }),
    spawnFailure: () => undefined,
  }
}

beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-custom-executable-')
  await data.writeModel('demo')
  exe = join(data.root, 'custom server.exe')
  await writeFile(exe, '#!/bin/sh\nexit 0\n')
  await chmod(exe, 0o755)
  managed = await data.writeBackend('llamacpp-upstream', 'b6325', 'macos-arm64')
  launched.length = 0
  stopped.length = 0
  fallback.mockClear()
  reported.length = 0
  startupFailure = undefined
  runtime = new LlamacppRuntime({
    layout: data.layout,
    registry: new ModelRegistry(data.layout),
    instanceId: 'custom-executable-test',
    readSettings: async () => settings,
    ensureBackendReady: async (backend, version) => ({ backend, version, exePath: managed }),
    backendFallback: fallback,
    emit: (name, payload) => {
      if (name === 'backend:runtime-reported') reported.push(payload)
    },
    spawn: async (spec) => {
      launched.push(spec)
      if (startupFailure) throw startupFailure
      return { process: fakeProcess(spec), readyVia: 'log' }
    },
  })
})

afterEach(async () => {
  await runtime.dispose()
  await data.cleanup()
})

describe('custom executable lifecycle', () => {
  it('keeps the custom file through context growth and recreation, then restores managed on an ordinary load', async () => {
    await runtime.load('demo', { exePath: exe, versionBackend: 'custom/llama-server' })
    expect(await runtime.autoIncreaseCtx('demo')).toMatchObject({ ok: true })
    expect(await runtime.recreateSession('demo')).toMatchObject({ ok: true })
    expect(launched.map((spec) => spec.exe)).toEqual([exe, exe, exe])
    expect(stopped).toEqual([exe, exe])
    await expect(runtime.unload('demo')).resolves.toEqual({ success: true })
    expect(runtime.list()).toEqual([])
    await runtime.load('demo')
    expect(launched.at(-1)?.exe).toBe(managed)
    expect(fallback).not.toHaveBeenCalled()
  })

  it('does not let model settings substitute the custom backend identity', async () => {
    await runtime.load('demo', {
      exePath: exe,
      versionBackend: 'custom/llama-server',
      overrides: { version_backend: 'b6325/macos-arm64' },
    })
    expect(launched.map((spec) => spec.exe)).toEqual([exe])
    expect(reported).toEqual([expect.objectContaining({ effectiveVersionBackend: 'custom/llama-server' })])
  })

  it('fails before any process or managed resolver for an invalid explicit selection', async () => {
    for (const exePath of [join(data.root, 'missing.exe'), data.root, 'relative.exe']) {
      await expect(
        runtime.load('demo', { exePath, versionBackend: 'custom/llama-server' })
      ).rejects.toMatchObject({ code: 'BINARY_NOT_FOUND' })
    }
    expect(launched).toEqual([])
    expect(runtime.list()).toEqual([])
  })

  it('never retries a failed custom startup on a managed build', async () => {
    startupFailure = new AtomicCoreError('GPU_BACKEND_INCOMPATIBLE', 'Fixture startup failure')
    await expect(
      runtime.load('demo', { exePath: exe, versionBackend: 'custom/llama-server' })
    ).rejects.toMatchObject({ code: 'GPU_BACKEND_INCOMPATIBLE' })
    expect(launched.map((spec) => spec.exe)).toEqual([exe])
    expect(fallback).not.toHaveBeenCalled()
    expect(runtime.list()).toEqual([])
  })

  it('shuts down the selected custom process', async () => {
    await runtime.load('demo', { exePath: exe, versionBackend: 'custom/llama-server' })
    await runtime.shutdown()
    expect(stopped).toEqual([exe])
    expect(runtime.list()).toEqual([])
  })

  it('does not spawn for a cancelled custom load', async () => {
    const controller = new AbortController()
    controller.abort()
    await expect(
      runtime.load('demo', { exePath: exe, versionBackend: 'custom/llama-server', signal: controller.signal })
    ).rejects.toMatchObject({ code: 'MODEL_LOAD_CANCELLED' })
    expect(launched).toEqual([])
    expect(runtime.list()).toEqual([])
  })
})
