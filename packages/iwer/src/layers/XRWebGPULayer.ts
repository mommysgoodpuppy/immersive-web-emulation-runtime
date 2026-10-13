/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

import { P_DEVICE, P_SESSION, P_VIEW, P_WEBGPU_LAYER } from "../private.js";
import { XRSession } from "../session/XRSession.js";
import { XRView } from "../views/XRView.js";
import { XRViewport } from "../views/XRViewport.js";
import { XRLayer } from "./XRWebGLLayer.js";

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
  textureType?: "texture" | "texture-array";
};

type WebGPUCanvasConfig = {
  canvas?: { width: number; height: number };
  context?: GPUCanvasContextLike | null;
  device: GPUDeviceLike;
  format: GPUTextureFormatLike;
  width?: number;
  height?: number;
  present?: () => void;
};

type CompositionResources = {
  mirrorPipeline: GPURenderPipelineLike;
  sampler: GPUSamplerLike;
  mirrorBindGroupLayout: GPUBindGroupLayoutLike;
};

const DEFAULT_COLOR_FORMAT: GPUTextureFormatLike = "bgra8unorm";
const DEFAULT_DEPTH_FORMAT: GPUTextureFormatLike = "depth24plus";
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function getWebGPUOutputSize(webgpu: WebGPUCanvasConfig): { width: number; height: number } {
  const width = webgpu.canvas?.width ?? webgpu.width;
  const height = webgpu.canvas?.height ?? webgpu.height;
  assert(
    Number.isFinite(width) && Number.isFinite(height) && width! > 0 && height! > 0,
    "XRGPUBinding requires XRDeviceOptions.webgpu to provide canvas or width/height",
  );
  return { width: width!, height: height! };
}

export class XRProjectionLayer extends XRLayer {
  [P_WEBGPU_LAYER]: {
    session: XRSession;
    device: GPUDeviceLike;
    colorTexture: GPUTextureLike;
    depthTexture: GPUTextureLike | null;
    colorFormat: GPUTextureFormatLike;
    depthStencilFormat: GPUTextureFormatLike | null;
    textureWidth: number;
    textureHeight: number;
    textureType: "texture" | "texture-array";
    fixedFoveation: number;
    compositionResources?: CompositionResources;
    mirrorBindGroup?: any;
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
      throw new DOMException("Session has ended", "InvalidStateError");
    }

    const textureType = layerInit.textureType ?? "texture-array";
    const colorFormat = layerInit.colorFormat ?? DEFAULT_COLOR_FORMAT;
    const depthStencilFormat = layerInit.depthStencilFormat ?? DEFAULT_DEPTH_FORMAT;
    const depthOrArrayLayers = textureType === "texture-array" ? 2 : 1;

    const gpuTextureUsage = (globalThis as unknown as { GPUTextureUsage?: any })
      .GPUTextureUsage;
    assert(gpuTextureUsage, "GPUTextureUsage is not available on globalThis");

    this[P_WEBGPU_LAYER] = {
      session,
      device,
      colorTexture: device.createTexture({
        size: { width, height, depthOrArrayLayers },
        format: colorFormat,
        dimension: "2d",
        sampleCount: 1,
        usage: gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING |
          gpuTextureUsage.COPY_SRC,
      }),
      depthTexture: device.createTexture({
        size: { width, height, depthOrArrayLayers },
        format: depthStencilFormat,
        dimension: "2d",
        sampleCount: 1,
        usage: gpuTextureUsage.RENDER_ATTACHMENT |
          gpuTextureUsage.TEXTURE_BINDING,
      }),
      colorFormat,
      depthStencilFormat,
      textureWidth: width,
      textureHeight: height,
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
      throw new DOMException("Session has ended", "InvalidStateError");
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
      "XRGPUBinding.createProjectionLayer requires XRDeviceOptions.webgpu",
    );

    const scaleFactor = layerInit.scaleFactor ?? 1;
    assert(
      Number.isFinite(scaleFactor) && scaleFactor > 0,
      "XRGPUBinding.createProjectionLayer requires a positive scaleFactor",
    );

    // Varggles assumes each eye was rendered into a square target.
    // Use square eye textures as a sanity-check path to match Aardvark's setup.
    const { width: outputWidth, height: outputHeight } = getWebGPUOutputSize(webgpu);
    const eyeSize = Math.max(
      1,
      Math.floor(Math.max(outputWidth / 2, outputHeight) * scaleFactor),
    );
    const width = eyeSize;
    const height = eyeSize;

    return new XRProjectionLayer(this.session, this.device, layerInit, width, height);
  }

  getViewSubImage(layer: XRProjectionLayer, view: XRView) {
    if (layer[P_WEBGPU_LAYER].session !== this.session) {
      throw new DOMException(
        "Projection layer was created by a different XRSession",
        "InvalidStateError",
      );
    }

    if (view[P_VIEW].session !== this.session) {
      throw new DOMException(
        "View was created by a different XRSession",
        "InvalidStateError",
      );
    }

    const baseArrayLayer = view.eye === "right" ? 1 : 0;

    return {
      viewport: new XRViewport(0, 0, layer.textureWidth, layer.textureHeight),
      colorTexture: layer.colorTexture,
      depthStencilTexture: layer.depthStencilTexture,
      getViewDescriptor() {
        return {
          dimension: "2d",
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
    assert(gpuShaderStage, "GPUShaderStage is not available on globalThis");
    const mirrorBindGroupLayout = config.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: gpuShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 1,
          visibility: gpuShaderStage.FRAGMENT,
          texture: {
            sampleType: "float",
            viewDimension: "2d-array",
          },
        },
      ],
    });

    const mirrorPipeline = config.device.createRenderPipeline({
      layout: config.device.createPipelineLayout({
        bindGroupLayouts: [mirrorBindGroupLayout],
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
        entryPoint: "main",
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
        entryPoint: "main",
        targets: [{ format: config.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    const resources = {
      mirrorPipeline,
      sampler: config.device.createSampler({
        magFilter: "linear",
        minFilter: "linear",
      }),
      mirrorBindGroupLayout,
    };

    (config as WebGPUCanvasConfig & { __iwerResources?: CompositionResources }).__iwerResources =
      resources;

    return resources;
  }

  static composeProjectionLayer(
    layer: XRProjectionLayer,
    webgpu: WebGPUCanvasConfig,
  ): void {
    if (!webgpu.context) {
      return;
    }
    const resources = XRGPUBinding.getCompositionResources(webgpu);
    const layerState = layer[P_WEBGPU_LAYER];
    if (layerState.compositionResources !== resources) {
      layerState.compositionResources = resources;
      const colorTexture = layerState.colorTexture;
      const colorArrayView = colorTexture.createView({
        dimension: "2d-array",
        baseArrayLayer: 0,
        arrayLayerCount: 2,
      });
      layerState.mirrorBindGroup = webgpu.device.createBindGroup({
        layout: resources.mirrorBindGroupLayout,
        entries: [
          { binding: 0, resource: resources.sampler },
          {
            binding: 1,
            resource: colorArrayView,
          },
        ],
      });
    }
    const encoder = webgpu.device.createCommandEncoder();

    const mirrorTexture = webgpu.context.getCurrentTexture();
    const mirrorPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: mirrorTexture.createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    mirrorPass.setPipeline(resources.mirrorPipeline);
    mirrorPass.setBindGroup(0, layerState.mirrorBindGroup);
    mirrorPass.draw(12, 1, 0, 0);
    mirrorPass.end();

    webgpu.device.queue.submit([encoder.finish()]);
    webgpu.present?.();
  }
}
