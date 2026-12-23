// Texterkennung für Etiketten. Läuft komplett auf dem Gerät: Programm und
// Modelle liegen neben dieser Datei, das Foto wird nirgendwohin geschickt.
// Quellen: PP-OCRv6 small (PaddleOCR, Apache 2.0) und onnxruntime-web (MIT).
(() => {
  const base = new URL('./', document.currentScript.src).href;
  const waiting = new Map();
  let worker;
  let nextId = 0;

  function start() {
    const w = new Worker(base + 'worker.js', { type: 'module' });
    w.onmessage = ({ data }) => {
      const job = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) job?.reject(new Error(data.error));
      else job?.resolve(JSON.stringify(data.lines));
    };
    w.onerror = () => {
      for (const job of waiting.values()) {
        job.reject(new Error('Texterkennung konnte nicht geladen werden.'));
      }
      waiting.clear();
      w.terminate();
      worker = undefined; // nächster Versuch lädt neu
    };
    return w;
  }

  /** Liefert die Zeilen als JSON: [{text, height, confidence, x, y, w}]. */
  window.fluidtrackReadLabel = (bytes) =>
    new Promise((resolve, reject) => {
      worker ??= start();
      const id = nextId++;
      waiting.set(id, { resolve, reject });
      worker.postMessage({ id, bytes });
    });

  /** Verkleinert das Foto auf höchstens [max] Pixel Kantenlänge (JPEG). */
  window.fluidtrackShrink = async (bytes, max) => {
    const img = await createImageBitmap(new Blob([bytes]));
    const f = Math.min(1, max / Math.max(img.width, img.height));
    const c = document.createElement('canvas');
    c.width = Math.round(img.width * f);
    c.height = Math.round(img.height * f);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    img.close();
    const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.75));
    return new Uint8Array(await blob.arrayBuffer());
  };
})();
