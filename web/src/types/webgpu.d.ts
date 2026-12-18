export interface GpuSupportedLimits {
  readonly maxBufferSize?: number;
  readonly maxStorageBufferBindingSize?: number;
  readonly maxTextureDimension2D?: number;
  readonly maxComputeWorkgroupStorageSize?: number;
  readonly maxComputeInvocationsPerWorkgroup?: number;
  readonly [key: string]: number | undefined;
}

export interface GpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
  readonly isFallbackAdapter?: boolean;
}

export interface GpuDeviceLike {
  readonly features?: ReadonlySet<string>;
  readonly limits?: GpuSupportedLimits;
  destroy?(): void;
}

export interface GpuAdapterLike {
  readonly features?: ReadonlySet<string>;
  readonly limits?: GpuSupportedLimits;
  readonly isFallbackAdapter?: boolean;
  readonly info?: GpuAdapterInfoLike;
  requestAdapterInfo?(): Promise<GpuAdapterInfoLike>;
  requestDevice?(descriptor?: Record<string, unknown>): Promise<GpuDeviceLike>;
}

export interface GpuNavigatorLike {
  requestAdapter(options?: {
    powerPreference?: 'low-power' | 'high-performance';
    forceFallbackAdapter?: boolean;
  }): Promise<GpuAdapterLike | null>;
}

export interface MlContextLike {
  destroy?(): void;
}

export interface MlNavigatorLike {
  createContext(options?: {
    deviceType?: 'npu' | 'gpu' | 'cpu';
    powerPreference?: 'default' | 'high-performance' | 'low-power';
  }): Promise<MlContextLike>;
}

declare global {
  interface Navigator {
    readonly gpu?: GpuNavigatorLike;
    readonly ml?: MlNavigatorLike;
  }

  interface WorkerNavigator {
    readonly gpu?: GpuNavigatorLike;
    readonly ml?: MlNavigatorLike;
  }

  interface Window {
    __UNIOMR_LAST_RESULT__?: unknown;
    __UNIOMR_GET_STATE__?: () => unknown;
    __UNIOMR_DEBUG__?: Record<string, unknown>;
  }
}
