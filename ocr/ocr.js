// Texterkennung für Etiketten. Läuft komplett auf dem Gerät: Programm und
// Sprachdaten liegen neben dieser Datei, das Foto wird nirgendwohin geschickt.
// Quellen: tesseract.js, tesseract.js-core, @tesseract.js-data/deu (npm).
(() => {
  const base = new URL('./', document.currentScript.src).href;
  let worker;

  function script(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = resolve;
      s.onerror = () => {
        s.remove();
        reject(new Error('Texterkennung konnte nicht geladen werden.'));
      };
      document.head.append(s);
    });
  }

  async function createWorker() {
    if (!window.Tesseract) await script(base + 'tesseract.min.js');
    const w = await Tesseract.createWorker('deu', 1, {
      workerPath: base + 'worker.min.js',
      corePath: base + 'tesseract-core-simd-lstm.wasm.js',
      langPath: base,
      workerBlobURL: false,
    });
    // 11 = Text in beliebiger Anordnung, passend für Etiketten
    await w.setParameters({ tessedit_pageseg_mode: '11' });
    return w;
  }

  /** Liefert die Zeilen als JSON: [{text, height, confidence}]. */
  window.fluidtrackReadLabel = async (bytes) => {
    worker ??= createWorker();
    let w;
    try {
      w = await worker;
    } catch (e) {
      worker = undefined; // nächster Versuch lädt neu
      throw e;
    }
    const { data } = await w.recognize(new Blob([bytes]), {}, { blocks: true });
    const lines = (data.blocks ?? [])
      .flatMap((b) => b.paragraphs)
      .flatMap((p) => p.lines)
      .map((l) => ({
        text: l.text.trim(),
        height: l.bbox.y1 - l.bbox.y0,
        confidence: l.confidence,
      }));
    return JSON.stringify(lines);
  };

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
