declare module '*/wasm/mscz_wasm.js' {
  export function initMsczWasm(wasmUrl?: string | URL | Uint8Array | ArrayBuffer): Promise<void>;
  export function bekernToMscz(bekernText: string, title?: string): Uint8Array;
  export function musicXmlToMscz(musicXml: string, title?: string): Uint8Array;
  export function bekernToMusicXml(bekernText: string, title?: string): string;
  export function bekernToMsczAndMusicXml(
    bekernText: string,
    title?: string,
  ): { msczBytes: Uint8Array; musicXml: string };
  export function bekernToMsczAndMusicXmlLenient(
    bekernText: string,
    title?: string,
  ): { msczBytes: Uint8Array; musicXml: string };
  export function validateBekernSyntax(bekernText: string): boolean;
  export function stitchPagesBekern(pages: string[] | string): string;
}
