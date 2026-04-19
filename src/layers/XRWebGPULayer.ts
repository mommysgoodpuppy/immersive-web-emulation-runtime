/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

import { mat4 } from 'gl-matrix';
import { P_DEVICE, P_SESSION, P_VIEW, P_WEBGPU_LAYER } from '../private.js';
import { XRSession } from '../session/XRSession.js';
import { XRView } from '../views/XRView.js';
import { XRViewport } from '../views/XRViewport.js';
import { XRLayer } from './XRWebGLLayer.js';

type GPUCanvasContextLike = any;
type GPUDeviceLike = any;
type GPUTextureLike = any;
type GPUTextureFormatLike = string;
type GPURenderPipelineLike = any;
type GPUSamplerLike = any;
type GPUBindGroupLayoutLike = any;

type ProjectionLayerInit = {
  colorFormat?: GPUTextureFormatLike;
  depthStencilFormat?: GPUTextureFormatLike;
  scaleFactor?: number;
  textureType?: 'texture' | 'texture-array';
};

type WebGPUCanvasConfig = {
  canvas: { width: number; height: number };
  context: GPUCanvasContextLike;
  device: GPUDeviceLike;
  format: GPUTextureFormatLike;
  present?: () => void;
};

type CompositionResources = {
  pipeline: GPURenderPipelineLike;
  vargglesPipeline: GPURenderPipelineLike;
  sampler: GPUSamplerLike;
  bindGroupLayout: GPUBindGroupLayoutLike;
  vargglesBindGroupLayout: GPUBindGroupLayoutLike;
  uniformBuffer: any;
};

type ReadbackTarget = {
  width: number;
  height: number;
  bytesPerRow: number;
  bufferSize: number;
  buffer: any;
};

type FrameStats = {
  avgLuma: number;
  maxChannel: number;
  nonZeroSamples: number;
};

type BlackFrameDebugger = {
  pending: boolean;
  consecutiveBlackFrames: number;
  inspectedFrames: number;
  lastError: Error | null;
  lastSourceStatsLeft: FrameStats | null;
  lastSourceStatsRight: FrameStats | null;
  lastMirrorStats: FrameStats | null;
  sourceLeft: ReadbackTarget | null;
  sourceRight: ReadbackTarget | null;
  mirror: ReadbackTarget | null;
};

const DEFAULT_COLOR_FORMAT: GPUTextureFormatLike = 'bgra8unorm';
const DEFAULT_DEPTH_FORMAT: GPUTextureFormatLike = 'depth24plus';
const VARGGLES_UNIFORM_FLOAT_COUNT = 20;
const VARGGLES_UNIFORM_BUFFER_SIZE =
  VARGGLES_UNIFORM_FLOAT_COUNT * Float32Array.BYTES_PER_ELEMENT;

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function alignTo256(value: number): number {
  return Math.ceil(value / 256) * 256;
}

function updateVargglesUniforms(
  layer: XRProjectionLayer,
  resources: CompositionResources,
  flipY: boolean,
  swapEyes: boolean,
) {
  const deviceState = layer[P_WEBGPU_LAYER].session[P_SESSION].device[P_DEVICE];
  const headsetQuat = deviceState.quaternion?.quat;
  const rotation = mat4.create();
  const inverseRotation = mat4.create();

  if (headsetQuat) {
    mat4.fromQuat(rotation, headsetQuat);
    mat4.invert(inverseRotation, rotation);
  } else {
    mat4.identity(inverseRotation);
  }

  inverseRotation[8] *= -1;
  inverseRotation[9] *= -1;
  inverseRotation[10] *= -1;

  const uniformData = new Float32Array(VARGGLES_UNIFORM_FLOAT_COUNT);
  uniformData.set(inverseRotation, 0);
  uniformData[16] = flipY ? 1 : 0;
  uniformData[17] = swapEyes ? 1 : 0;
  uniformData[18] = deviceState.fovy
    ? deviceState.fovy * 0.5
    : (112 / 2) * (Math.PI / 180);
  uniformData[19] = 0;

  layer[P_WEBGPU_LAYER].device.queue.writeBuffer(
    resources.uniformBuffer,
    0,
    uniformData,
  );
}

function createReadbackTarget(
  webgpu: WebGPUCanvasConfig,
  width: number,
  height: number,
): ReadbackTarget {
  const gpuBufferUsage = (globalThis as unknown as { GPUBufferUsage?: any })
    .GPUBufferUsage;
  assert(gpuBufferUsage, 'GPUBufferUsage is not available on globalThis');

  const bytesPerRow = alignTo256(width * 4);
  const bufferSize = bytesPerRow * height;

  return {
    width,
    height,
    bytesPerRow,
    bufferSize,
    buffer: webgpu.device.createBuffer({
      size: bufferSize,
      usage: gpuBufferUsage.COPY_DST | gpuBufferUsage.MAP_READ,
    }),
  };
}

function analyzeReadback(
  data: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
): FrameStats {
  const sampleColumns = Math.min(width, 16);
  const sampleRows = Math.min(height, 16);
  let totalLuma = 0;
  let maxChannel = 0;
  let nonZeroSamples = 0;
  let sampleCount = 0;

  for (let yIndex = 0; yIndex < sampleRows; yIndex++) {
    const y = Math.floor((yIndex * height) / sampleRows);
    for (let xIndex = 0; xIndex < sampleColumns; xIndex++) {
      const x = Math.floor((xIndex * width) / sampleColumns);
      const offset = (y * bytesPerRow) + (x * 4);
      const r = data[offset];
      const g = data[offset + 1];
      const b = data[offset + 2];
      maxChannel = Math.max(maxChannel, r, g, b);
      if (r !== 0 || g !== 0 || b !== 0) {
        nonZeroSamples++;
      }
      totalLuma += (r + g + b) / 3;
      sampleCount++;
    }
  }

  return {
    avgLuma: sampleCount > 0 ? totalLuma / sampleCount : 0,
    maxChannel,
    nonZeroSamples,
  };
}

function formatStats(label: string, stats: FrameStats | null): string {
  if (!stats) {
    return `${label}=unavailable`;
  }

  return `${label}=avg:${stats.avgLuma.toFixed(2)} max:${stats.maxChannel} nonZero:${stats.nonZeroSamples}`;
}

function getDebugger(webgpu: WebGPUCanvasConfig): BlackFrameDebugger {
  const configWithDebugger = webgpu as WebGPUCanvasConfig & {
    __iwerDebugger?: BlackFrameDebugger;
  };

  if (!configWithDebugger.__iwerDebugger) {
    configWithDebugger.__iwerDebugger = {
      pending: false,
      consecutiveBlackFrames: 0,
      inspectedFrames: 0,
      lastError: null,
      lastSourceStatsLeft: null,
      lastSourceStatsRight: null,
      lastMirrorStats: null,
      sourceLeft: null,
      sourceRight: null,
      mirror: null,
    };
  }

  return configWithDebugger.__iwerDebugger;
}

function queueBlackFrameCheck(
  layer: XRProjectionLayer,
  webgpu: WebGPUCanvasConfig,
  encoder: any,
  mirrorTexture: any,
): void {
  const debuggerState = getDebugger(webgpu);
  if (debuggerState.lastError) {
    throw debuggerState.lastError;
  }
  if (debuggerState.pending) {
    return;
  }

  if (
    !debuggerState.sourceLeft ||
    debuggerState.sourceLeft.width !== layer.textureWidth ||
    debuggerState.sourceLeft.height !== layer.textureHeight
  ) {
    debuggerState.sourceLeft = createReadbackTarget(
      webgpu,
      layer.textureWidth,
      layer.textureHeight,
    );
  }

  if (
    !debuggerState.sourceRight ||
    debuggerState.sourceRight.width !== layer.textureWidth ||
    debuggerState.sourceRight.height !== layer.textureHeight
  ) {
    debuggerState.sourceRight = createReadbackTarget(
      webgpu,
      layer.textureWidth,
      layer.textureHeight,
    );
  }

  if (
    !debuggerState.mirror ||
    debuggerState.mirror.width !== webgpu.canvas.width ||
    debuggerState.mirror.height !== webgpu.canvas.height
  ) {
    debuggerState.mirror = createReadbackTarget(
      webgpu,
      webgpu.canvas.width,
      webgpu.canvas.height,
    );
  }

  encoder.copyTextureToBuffer(
    {
      texture: layer.colorTexture,
      origin: { x: 0, y: 0, z: 0 },
    },
    {
      buffer: debuggerState.sourceLeft.buffer,
      bytesPerRow: debuggerState.sourceLeft.bytesPerRow,
      rowsPerImage: debuggerState.sourceLeft.height,
    },
    {
      width: debuggerState.sourceLeft.width,
      height: debuggerState.sourceLeft.height,
      depthOrArrayLayers: 1,
    },
  );

  encoder.copyTextureToBuffer(
    {
      texture: layer.colorTexture,
      origin: { x: 0, y: 0, z: 1 },
    },
    {
      buffer: debuggerState.sourceRight.buffer,
      bytesPerRow: debuggerState.sourceRight.bytesPerRow,
      rowsPerImage: debuggerState.sourceRight.height,
    },
    {
      width: debuggerState.sourceRight.width,
      height: debuggerState.sourceRight.height,
      depthOrArrayLayers: 1,
    },
  );

  encoder.copyTextureToBuffer(
    {
      texture: mirrorTexture,
      origin: { x: 0, y: 0, z: 0 },
    },
    {
      buffer: debuggerState.mirror.buffer,
      bytesPerRow: debuggerState.mirror.bytesPerRow,
      rowsPerImage: debuggerState.mirror.height,
    },
    {
      width: debuggerState.mirror.width,
      height: debuggerState.mirror.height,
      depthOrArrayLayers: 1,
    },
  );

  debuggerState.pending = true;

  const gpuMapMode = (globalThis as unknown as { GPUMapMode?: any }).GPUMapMode;
  assert(gpuMapMode, 'GPUMapMode is not available on globalThis');

  webgpu.device.queue.onSubmittedWorkDone()
    .then(async () => {
      const sourceTargetLeft = debuggerState.sourceLeft;
      const sourceTargetRight = debuggerState.sourceRight;
      const mirrorTarget = debuggerState.mirror;
      assert(sourceTargetLeft, 'Missing left source readback target');
      assert(sourceTargetRight, 'Missing right source readback target');
      assert(mirrorTarget, 'Missing mirror readback target');

      await sourceTargetLeft.buffer.mapAsync(gpuMapMode.READ);
      await sourceTargetRight.buffer.mapAsync(gpuMapMode.READ);
      await mirrorTarget.buffer.mapAsync(gpuMapMode.READ);

      const sourceDataLeft = new Uint8Array(sourceTargetLeft.buffer.getMappedRange());
      const sourceDataRight = new Uint8Array(sourceTargetRight.buffer.getMappedRange());
      const mirrorData = new Uint8Array(mirrorTarget.buffer.getMappedRange());

      debuggerState.lastSourceStatsLeft = analyzeReadback(
        sourceDataLeft,
        sourceTargetLeft.width,
        sourceTargetLeft.height,
        sourceTargetLeft.bytesPerRow,
      );
      debuggerState.lastSourceStatsRight = analyzeReadback(
        sourceDataRight,
        sourceTargetRight.width,
        sourceTargetRight.height,
        sourceTargetRight.bytesPerRow,
      );
      debuggerState.lastMirrorStats = analyzeReadback(
        mirrorData,
        mirrorTarget.width,
        mirrorTarget.height,
        mirrorTarget.bytesPerRow,
      );

      sourceTargetLeft.buffer.unmap();
      sourceTargetRight.buffer.unmap();
      mirrorTarget.buffer.unmap();

      debuggerState.inspectedFrames++;

      const mirrorLooksBlack =
        debuggerState.lastMirrorStats.maxChannel <= 2 &&
        debuggerState.lastMirrorStats.avgLuma <= 0.5;

      if (mirrorLooksBlack) {
        debuggerState.consecutiveBlackFrames++;
        if (debuggerState.consecutiveBlackFrames >= 10) {
          debuggerState.lastError = new Error(
            `XR mirror stayed black for ${debuggerState.consecutiveBlackFrames} consecutive frames ` +
              `after ${debuggerState.inspectedFrames} inspected frames. ` +
              `${formatStats('sourceLeft', debuggerState.lastSourceStatsLeft)} ` +
              `${formatStats('sourceRight', debuggerState.lastSourceStatsRight)} ` +
              `${formatStats('mirror', debuggerState.lastMirrorStats)}`,
          );
        }
      } else {
        debuggerState.consecutiveBlackFrames = 0;
      }

      debuggerState.pending = false;
    })
    .catch((error: unknown) => {
      debuggerState.pending = false;
      debuggerState.lastError = error instanceof Error
        ? error
        : new Error(`WebGPU XR readback failed: ${String(error)}`);
    });
}

export class XRProjectionLayer extends XRLayer {
  [P_WEBGPU_LAYER]: {
    session: XRSession;
    device: GPUDeviceLike;
    colorTexture: GPUTextureLike;
    packedColorTexture: GPUTextureLike;
    processedColorTexture: GPUTextureLike;
    depthTexture: GPUTextureLike | null;
    colorFormat: GPUTextureFormatLike;
    depthStencilFormat: GPUTextureFormatLike | null;
    textureWidth: number;
    textureHeight: number;
    packedTextureWidth: number;
    packedTextureHeight: number;
    processedTextureWidth: number;
    processedTextureHeight: number;
    textureType: 'texture' | 'texture-array';
    fixedFoveation: number;
  };

  constructor(
    session: XRSession,
    device: GPUDeviceLike,
    layerInit: ProjectionLayerInit,
    width: number,
    height: number,
  ) {
    super();

    if (session[P_SESSION].ended) {
      throw new DOMException('Session has ended', 'InvalidStateError');
    }

    const textureType = layerInit.textureType ?? 'texture-array';
    const colorFormat = layerInit.colorFormat ?? DEFAULT_COLOR_FORMAT;
    const depthStencilFormat = layerInit.depthStencilFormat ?? DEFAULT_DEPTH_FORMAT;
    const depthOrArrayLayers = textureType === 'texture-array' ? 2 : 1;
    const packedTextureWidth = width * 2;
    const packedTextureHeight = height;
    const processedTextureWidth = packedTextureWidth;
    const processedTextureHeight = packedTextureWidth;

    const gpuTextureUsage = (globalThis as unknown as { GPUTextureUsage?: any })
      .GPUTextureUsage;
    assert(gpuTextureUsage, 'GPUTextureUsage is not available on globalThis');

    this[P_WEBGPU_LAYER] = {
      session,
      device,
      colorTexture: device.createTexture({
        size: { width, height, depthOrArrayLayers },
        format: colorFormat,
        dimension: '2d',
        sampleCount: 1,
        usage:
          gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING |
          gpuTextureUsage.COPY_SRC,
      }),
      packedColorTexture: device.createTexture({
        size: { width: packedTextureWidth, height: packedTextureHeight, depthOrArrayLayers: 1 },
        format: colorFormat,
        dimension: '2d',
        sampleCount: 1,
        usage:
          gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING |
          gpuTextureUsage.COPY_SRC,
      }),
      processedColorTexture: device.createTexture({
        size: {
          width: processedTextureWidth,
          height: processedTextureHeight,
          depthOrArrayLayers: 1,
        },
        format: 'rgba8unorm',
        dimension: '2d',
        sampleCount: 1,
        usage:
          gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING |
          gpuTextureUsage.COPY_SRC,
      }),
      depthTexture: device.createTexture({
        size: { width, height, depthOrArrayLayers },
        format: depthStencilFormat,
        dimension: '2d',
        sampleCount: 1,
        usage:
          gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING,
      }),
      colorFormat,
      depthStencilFormat,
      textureWidth: width,
      textureHeight: height,
      packedTextureWidth,
      packedTextureHeight,
      processedTextureWidth,
      processedTextureHeight,
      textureType,
      fixedFoveation: 0,
    };
  }

  get textureWidth(): number {
    return this[P_WEBGPU_LAYER].textureWidth;
  }

  get textureHeight(): number {
    return this[P_WEBGPU_LAYER].textureHeight;
  }

  get colorTexture(): GPUTextureLike {
    return this[P_WEBGPU_LAYER].colorTexture;
  }

  get depthStencilTexture(): GPUTextureLike | null {
    return this[P_WEBGPU_LAYER].depthTexture;
  }

  get packedColorTexture(): GPUTextureLike {
    return this[P_WEBGPU_LAYER].packedColorTexture;
  }

  get processedColorTexture(): GPUTextureLike {
    return this[P_WEBGPU_LAYER].processedColorTexture;
  }

  get packedTextureWidth(): number {
    return this[P_WEBGPU_LAYER].packedTextureWidth;
  }

  get packedTextureHeight(): number {
    return this[P_WEBGPU_LAYER].packedTextureHeight;
  }

  get processedTextureWidth(): number {
    return this[P_WEBGPU_LAYER].processedTextureWidth;
  }

  get processedTextureHeight(): number {
    return this[P_WEBGPU_LAYER].processedTextureHeight;
  }

  get colorFormat(): GPUTextureFormatLike {
    return this[P_WEBGPU_LAYER].colorFormat;
  }

  get depthStencilFormat(): GPUTextureFormatLike | null {
    return this[P_WEBGPU_LAYER].depthStencilFormat;
  }

  get ignoreDepthValues(): boolean {
    return this[P_WEBGPU_LAYER].depthTexture === null;
  }

  get fixedFoveation(): number {
    return this[P_WEBGPU_LAYER].fixedFoveation;
  }

  set fixedFoveation(value: number) {
    this[P_WEBGPU_LAYER].fixedFoveation = value;
  }
}

export class XRGPUBinding {
  readonly session: XRSession;
  readonly device: GPUDeviceLike;

  constructor(session: XRSession, device: GPUDeviceLike) {
    if (session[P_SESSION].ended) {
      throw new DOMException('Session has ended', 'InvalidStateError');
    }

    this.session = session;
    this.device = device;
  }

  getPreferredColorFormat(): GPUTextureFormatLike {
    return this.session[P_SESSION].device[P_DEVICE].webgpu?.format ??
      DEFAULT_COLOR_FORMAT;
  }

  createProjectionLayer(layerInit: ProjectionLayerInit = {}): XRProjectionLayer {
    const webgpu = this.session[P_SESSION].device[P_DEVICE].webgpu;
    assert(
      webgpu,
      'XRGPUBinding.createProjectionLayer requires XRDeviceOptions.webgpu',
    );

    const scaleFactor = layerInit.scaleFactor ?? 1;
    assert(
      Number.isFinite(scaleFactor) && scaleFactor > 0,
      'XRGPUBinding.createProjectionLayer requires a positive scaleFactor',
    );

    const width = Math.max(1, Math.floor((webgpu.canvas.width / 2) * scaleFactor));
    const height = Math.max(1, Math.floor(webgpu.canvas.height * scaleFactor));

    return new XRProjectionLayer(this.session, this.device, layerInit, width, height);
  }

  getViewSubImage(layer: XRProjectionLayer, view: XRView) {
    if (layer[P_WEBGPU_LAYER].session !== this.session) {
      throw new DOMException(
        'Projection layer was created by a different XRSession',
        'InvalidStateError',
      );
    }

    if (view[P_VIEW].session !== this.session) {
      throw new DOMException(
        'View was created by a different XRSession',
        'InvalidStateError',
      );
    }

    const baseArrayLayer = view.eye === 'right' ? 1 : 0;

    return {
      viewport: new XRViewport(0, 0, layer.textureWidth, layer.textureHeight),
      colorTexture: layer.colorTexture,
      depthStencilTexture: layer.depthStencilTexture,
      getViewDescriptor() {
        return {
          dimension: '2d',
          baseArrayLayer,
          arrayLayerCount: 1,
        };
      },
    };
  }

  static getCompositionResources(
    config: WebGPUCanvasConfig,
  ): CompositionResources {
    const existing = (config as WebGPUCanvasConfig & {
      __iwerResources?: CompositionResources;
    }).__iwerResources;
    if (existing) {
      return existing;
    }

    const gpuShaderStage = (globalThis as unknown as { GPUShaderStage?: any })
      .GPUShaderStage;
    assert(gpuShaderStage, 'GPUShaderStage is not available on globalThis');
    const gpuBufferUsage = (globalThis as unknown as { GPUBufferUsage?: any })
      .GPUBufferUsage;
    assert(gpuBufferUsage, 'GPUBufferUsage is not available on globalThis');

    const bindGroupLayout = config.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: gpuShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 1,
          visibility: gpuShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d-array',
          },
        },
      ],
    });

    const pipeline = config.device.createRenderPipeline({
      layout: config.device.createPipelineLayout({
        bindGroupLayouts: [bindGroupLayout],
      }),
      vertex: {
        module: config.device.createShaderModule({
          code: `
            struct VSOut {
              @builtin(position) position: vec4f,
              @location(0) uv: vec2f,
              @location(1) layer: f32,
            };

            @vertex
            fn main(@builtin(vertex_index) vertexIndex: u32) -> VSOut {
              var positions = array<vec2f, 12>(
                vec2f(-1.0, -1.0), vec2f(0.0, -1.0), vec2f(-1.0, 1.0),
                vec2f(-1.0, 1.0), vec2f(0.0, -1.0), vec2f(0.0, 1.0),
                vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0),
                vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0)
              );
              var uvs = array<vec2f, 12>(
                vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0),
                vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(1.0, 0.0),
                vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0),
                vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(1.0, 0.0)
              );
              var out: VSOut;
              out.position = vec4f(positions[vertexIndex], 0.0, 1.0);
              out.uv = uvs[vertexIndex];
              out.layer = select(0.0, 1.0, vertexIndex >= 6u);
              return out;
            }
          `,
        }),
        entryPoint: 'main',
      },
      fragment: {
        module: config.device.createShaderModule({
          code: `
            @group(0) @binding(0) var mirrorSampler: sampler;
            @group(0) @binding(1) var mirrorTexture: texture_2d_array<f32>;

            @fragment
            fn main(@location(0) uv: vec2f, @location(1) layer: f32) -> @location(0) vec4f {
              return textureSample(mirrorTexture, mirrorSampler, uv, i32(layer));
            }
          `,
        }),
        entryPoint: 'main',
        targets: [{ format: config.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const vargglesBindGroupLayout = config.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: gpuShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
          },
        },
        {
          binding: 1,
          visibility: gpuShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 2,
          visibility: gpuShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const vargglesPipeline = config.device.createRenderPipeline({
      layout: config.device.createPipelineLayout({
        bindGroupLayouts: [vargglesBindGroupLayout],
      }),
      vertex: {
        module: config.device.createShaderModule({
          code: `
            struct VertexOutput {
              @builtin(position) position : vec4<f32>,
              @location(0) uv : vec2<f32>,
            };

            @vertex
            fn vsMain(@builtin(vertex_index) vertexIndex : u32) -> VertexOutput {
              var positions = array<vec2<f32>, 3>(
                vec2<f32>(-1.0, -3.0),
                vec2<f32>(-1.0, 1.0),
                vec2<f32>(3.0, 1.0),
              );
              var output : VertexOutput;
              let position = positions[vertexIndex];
              output.position = vec4<f32>(position, 0.0, 1.0);
              output.uv = position * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
              return output;
            }
          `,
        }),
        entryPoint: 'vsMain',
      },
      fragment: {
        module: config.device.createShaderModule({
          code: `
            struct Uniforms {
              lookRotation : mat4x4<f32>,
              params : vec4<f32>,
            };

            @group(0) @binding(0) var inputTexture : texture_2d<f32>;
            @group(0) @binding(1) var inputSampler : sampler;
            @group(0) @binding(2) var<uniform> uniforms : Uniforms;

            struct VertexOutput {
              @builtin(position) position : vec4<f32>,
              @location(0) uv : vec2<f32>,
            };

            @fragment
            fn fsMain(input : VertexOutput) -> @location(0) vec4<f32> {
              let PI = 3.141592653589793;
              let HALF_PI = 0.5 * PI;
              let QUARTER_PI = 0.25 * PI;

              let xyFlipped = vec2<f32>(input.uv.x, 1.0 - input.uv.y);
              let xyNormalized = 2.0 * xyFlipped - vec2<f32>(1.0, 1.0);
              let xyAngles = xyNormalized * vec2<f32>(PI, HALF_PI);

              var xyEyeAngles = xyAngles;
              xyEyeAngles.y = xyEyeAngles.y * 2.0;

              let renderTopHalf = xyEyeAngles.y >= 0.0;
              if (renderTopHalf) {
                xyEyeAngles.y = xyEyeAngles.y - HALF_PI;
              } else {
                xyEyeAngles.y = xyEyeAngles.y + HALF_PI;
              }

              let fovScalar = tan(uniforms.params.z) / tan(QUARTER_PI);
              var lookupDirection = vec3<f32>(
                sin(xyAngles.x) * cos(xyEyeAngles.y),
                sin(xyEyeAngles.y),
                cos(xyAngles.x) * cos(xyEyeAngles.y),
              );
              lookupDirection = (uniforms.lookRotation * vec4<f32>(lookupDirection, 0.0)).xyz;

              var eyeUv = vec2<f32>(
                (((lookupDirection.x / max(abs(lookupDirection.z), 0.0001)) / fovScalar) + 1.0) * 0.5,
                (((lookupDirection.y / max(abs(lookupDirection.z), 0.0001)) / fovScalar) + 1.0) * 0.5,
              );
              eyeUv = clamp(eyeUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
              if (uniforms.params.x > 0.5) {
                eyeUv.y = 1.0 - eyeUv.y;
              }

              let useLeftHalf = select(renderTopHalf, !renderTopHalf, uniforms.params.y > 0.5);
              let sampleUv = vec2<f32>(
                eyeUv.x * 0.5 + select(0.5, 0.0, useLeftHalf),
                eyeUv.y,
              );
              return textureSample(inputTexture, inputSampler, sampleUv);
            }
          `,
        }),
        entryPoint: 'fsMain',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const resources = {
      pipeline,
      vargglesPipeline,
      sampler: config.device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
      }),
      bindGroupLayout,
      vargglesBindGroupLayout,
      uniformBuffer: config.device.createBuffer({
        size: VARGGLES_UNIFORM_BUFFER_SIZE,
        usage: gpuBufferUsage.UNIFORM | gpuBufferUsage.COPY_DST,
      }),
    };

    (config as WebGPUCanvasConfig & { __iwerResources?: CompositionResources }).__iwerResources =
      resources;

    return resources;
  }

  static composeProjectionLayer(
    layer: XRProjectionLayer,
    webgpu: WebGPUCanvasConfig,
  ): void {
    const debuggerState = getDebugger(webgpu);
    if (debuggerState.lastError) {
      throw debuggerState.lastError;
    }

    const resources = XRGPUBinding.getCompositionResources(webgpu);
    updateVargglesUniforms(layer, resources, true, true);
    const packedTexture = layer.packedColorTexture;
    const bindGroup = webgpu.device.createBindGroup({
      layout: resources.bindGroupLayout,
      entries: [
        { binding: 0, resource: resources.sampler },
        {
          binding: 1,
          resource: layer.colorTexture.createView({
            dimension: '2d-array',
            baseArrayLayer: 0,
            arrayLayerCount: 2,
          }),
        },
      ],
    });

    const encoder = webgpu.device.createCommandEncoder();
    const packedPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: packedTexture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    packedPass.setPipeline(resources.pipeline);
    packedPass.setBindGroup(0, bindGroup);
    packedPass.draw(12, 1, 0, 0);
    packedPass.end();

    const processedBindGroup = webgpu.device.createBindGroup({
      layout: resources.vargglesBindGroupLayout,
      entries: [
        { binding: 0, resource: packedTexture.createView() },
        { binding: 1, resource: resources.sampler },
        { binding: 2, resource: { buffer: resources.uniformBuffer } },
      ],
    });
    const processedPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: layer.processedColorTexture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    processedPass.setPipeline(resources.vargglesPipeline);
    processedPass.setBindGroup(0, processedBindGroup);
    processedPass.draw(3, 1, 0, 0);
    processedPass.end();

    const mirrorTexture = webgpu.context.getCurrentTexture();
    const mirrorPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: mirrorTexture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    mirrorPass.setPipeline(resources.pipeline);
    mirrorPass.setBindGroup(0, bindGroup);
    mirrorPass.draw(12, 1, 0, 0);
    mirrorPass.end();

    queueBlackFrameCheck(layer, webgpu, encoder, mirrorTexture);

    webgpu.device.queue.submit([encoder.finish()]);
    webgpu.present?.();
  }
}
