export interface PdfViewport {
  readonly width: number;
  readonly height: number;
}

export interface PdfRenderTask {
  readonly promise: Promise<void>;
  cancel?(): void;
}

export interface PdfPageProxy {
  getViewport(params: { scale: number; rotation?: number }): PdfViewport;
  render(params: {
    canvasContext: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
    viewport: PdfViewport;
    background?: string;
  }): PdfRenderTask;
  cleanup?(): void;
}

export interface PdfDocumentProxy {
  readonly numPages: number;
  getPage(pageNumber: number): Promise<PdfPageProxy>;
  destroy?(): Promise<void>;
}

export interface PdfLoadingTask {
  readonly promise: Promise<PdfDocumentProxy>;
  destroy?(): Promise<void>;
}

export interface PdfJsModule {
  GlobalWorkerOptions: {
    workerSrc: string;
  };
  getDocument(
    src:
      | string
      | URL
      | Uint8Array
      | ArrayBuffer
      | { data: Uint8Array | ArrayBuffer; [key: string]: unknown },
  ): PdfLoadingTask;
}
