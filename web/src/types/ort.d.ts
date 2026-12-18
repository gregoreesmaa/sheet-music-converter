export type OrtTensorData =
  | Float32Array
  | Float64Array
  | Int32Array
  | Uint32Array
  | Int16Array
  | Uint16Array
  | Int8Array
  | Uint8Array
  | BigInt64Array
  | BigUint64Array
  | boolean[]
  | string[];

export interface OrtTensor<TData extends OrtTensorData = OrtTensorData> {
  readonly type: string;
  readonly dims: readonly number[];
  readonly size?: number;
  readonly location?: string;
  readonly data: TData;
  getData?(releaseData?: boolean): Promise<TData>;
  dispose?(): void;
}

export interface OrtTensorConstructor {
  new <TData extends OrtTensorData = OrtTensorData>(
    type: string,
    data: TData,
    dims: readonly number[],
  ): OrtTensor<TData>;
}

export interface OrtInferenceSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(
    feeds: Record<string, OrtTensor>,
    fetches?: Record<string, OrtTensor | null> | readonly string[],
    options?: Record<string, unknown>,
  ): Promise<Record<string, OrtTensor>>;
  release?(): Promise<void>;
}

export interface OrtExecutionProviderOption {
  name: string;
  deviceType?: string;
  powerPreference?: string;
  preferredLayout?: string;
  [key: string]: unknown;
}

export interface OrtSessionOptions {
  executionProviders?: Array<string | OrtExecutionProviderOption>;
  graphOptimizationLevel?: 'disabled' | 'basic' | 'extended' | 'all';
  enableCpuMemArena?: boolean;
  enableMemPattern?: boolean;
  executionMode?: 'sequential' | 'parallel';
  intraOpNumThreads?: number;
  interOpNumThreads?: number;
  preferredOutputLocation?: string | Record<string, string>;
  freeDimensionOverrides?: Record<string, number>;
  externalData?: Array<{ path: string; data: Uint8Array | ArrayBuffer | Blob | string }>;
  logSeverityLevel?: number;
  logVerbosityLevel?: number;
  [key: string]: unknown;
}

export interface OrtEnv {
  wasm: {
    wasmPaths?: string | Record<string, string>;
    numThreads?: number;
    simd?: boolean;
    proxy?: boolean;
    [key: string]: unknown;
  };
  webgpu?: {
    powerPreference?: string;
    validateInputContent?: boolean;
    profilingMode?: string;
    [key: string]: unknown;
  };
  logLevel?: 'verbose' | 'info' | 'warning' | 'error' | 'fatal';
  [key: string]: unknown;
}

export interface OrtNamespace {
  readonly env: OrtEnv;
  readonly Tensor: OrtTensorConstructor;
  readonly InferenceSession: {
    create(
      pathOrBuffer: string | Uint8Array | ArrayBuffer,
      options?: OrtSessionOptions,
    ): Promise<OrtInferenceSession>;
  };
}
