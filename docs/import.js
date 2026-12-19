// An uploaded SVG is decoded as an isolated image, never inserted into the page.
async function imageBlob(file) {
  if (file.size > 12 * 1024 * 1024) throw Error("Use a file smaller than 12 MB.");
  if (/\.png$/i.test(file.name)) {
    const header = new DataView(await file.slice(0, 24).arrayBuffer());
    if (header.byteLength < 24 || header.getUint32(0) !== 0x89504e47)
      throw Error("This PNG could not be read.");
    if (header.getUint32(16) * header.getUint32(20) > 16000000)
      throw Error("Reduce the PNG to 16 megapixels or less.");
    return file;
  }
  if (!/\.svg$/i.test(file.name)) throw Error("Add SVG or PNG drawings.");
  const text = await file.text();
  if (/<(?:image|script|foreignObject|text|animate|set)\b|<!ENTITY|@import|(?:href\s*=\s*['"]|url\(\s*['"]?)(?!#)/i.test(text))
    throw Error("Use a self-contained SVG. Convert text to outlines first.");
  return new Blob([text], {type:"image/svg+xml"});
}

async function raster(file) {
  const blob = await imageBlob(file);
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
    } catch {
      throw Error("Couldn’t open that drawing. Try exporting it as a PNG.");
    }
    const w = image.naturalWidth;
    const h = image.naturalHeight;
    if (!w || !h || Math.max(w/h, h/w) > 30) throw Error("Use a less elongated drawing.");
    const canvas = document.createElement("canvas");
    const scale = 768 / Math.max(w,h);
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!png) throw Error("Couldn’t read this drawing.");
    return png.arrayBuffer();
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function readFiles(files) {
  if (!files.length || files.length > 12) throw Error("Choose one to twelve drawing files.");
  const data = [];
  for (const file of files) data.push(await raster(file));
  return data;
}
