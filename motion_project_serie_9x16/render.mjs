#!/usr/bin/env node
/**
 * Deterministic 1080x1920 (9:16) 60fps Renderer for Sinal e Prazo "Na Prática" Series (ep2..ep6)
 * Usage:
 *   node render.mjs --ep ep2 --mode qa
 *   node render.mjs --ep ep2 --end-frame 472 --out ../work/ep2/video.mp4
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME_EXECUTABLE || "/usr/bin/google-chrome";
const WIDTH = 1080;
const HEIGHT = 1920;

const EP_DEFAULTS = {
  ep2: { frames: 472, qa: [1.45, 2.35, 4.45, 6.75] },
  ep3: { frames: 488, qa: [1.75, 4.10, 5.25, 6.95] },
  ep4: { frames: 492, qa: [1.75, 2.48, 4.45, 6.85] },
  ep5: { frames: 396, qa: [1.50, 3.65, 4.75, 6.15] },
  ep6: { frames: 464, qa: [1.70, 4.35, 6.45, 7.25] },
};

function parseArgs(argv) {
  const args = { ep: "ep2", mode: "render", startFrame: 0, endFrame: null, fps: 60, out: null };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--ep") args.ep = argv[++i];
    else if (k === "--mode") args.mode = argv[++i];
    else if (k === "--start-frame") args.startFrame = parseInt(argv[++i], 10);
    else if (k === "--end-frame") args.endFrame = parseInt(argv[++i], 10);
    else if (k === "--fps") args.fps = parseInt(argv[++i], 10);
    else if (k === "--out") args.out = argv[++i];
  }
  const def = EP_DEFAULTS[args.ep];
  if (!def) throw new Error(`Unknown episode: ${args.ep}`);
  if (args.endFrame === null) args.endFrame = def.frames;
  if (!args.out) args.out = `../work/${args.ep}/video.mp4`;
  return args;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".ttf": "font/ttf",
  ".svg": "image/svg+xml",
};

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const cleanUrl = (req.url || "/").split("?")[0];
      const filePath = path.join(rootDir, cleanUrl === "/" ? "index.html" : cleanUrl);
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      resolve({ server, url: `http://127.0.0.1:${server.address().port}` });
    });
  });
}

async function createPage(browser, baseUrl, ep, coords) {
  const page = await browser.newPage();
  await page.setViewport({ width: WIDTH, height: HEIGHT, deviceScaleFactor: 1 });
  await page.goto(`${baseUrl}/?ep=${ep}`, { waitUntil: "networkidle0" });
  await page.evaluate(async (epName, c) => {
    await document.fonts.ready;
    window.__initEpisode(epName, c);
  }, ep, coords);
  const cdp = await page.createCDPSession();
  return { page, cdp };
}

async function captureFrameBuf(page, cdp, frameIdx, fps, format = "jpeg") {
  await page.evaluate((f, r) => window.renderFrame(f, r), frameIdx, fps);
  const opts = format === "png"
    ? { format: "png", optimizeForSpeed: true }
    : { format: "jpeg", quality: 95, optimizeForSpeed: true };
  const { data } = await cdp.send("Page.captureScreenshot", opts);
  return Buffer.from(data, "base64");
}

async function main() {
  const args = parseArgs(process.argv);
  const coords = JSON.parse(fs.readFileSync(path.join(__dirname, "assets/coords_all.json"), "utf-8"));
  const { server, url } = await startStaticServer(__dirname);

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: "new",
    protocolTimeout: 180000,
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--disable-dev-shm-usage",
      `--window-size=${WIDTH},${HEIGHT}`,
      "--force-device-scale-factor=1",
      "--hide-scrollbars",
      "--disable-gpu",
      "--disable-software-rasterizer",
    ],
  });

  try {
    if (args.mode === "qa_all") {
      const outDir = path.resolve(__dirname, "../work/qa/serie_pre");
      fs.mkdirSync(outDir, { recursive: true });
      for (const ep of ["ep2", "ep3", "ep4", "ep5", "ep6"]) {
        const { page, cdp } = await createPage(browser, url, ep, coords);
        for (const sec of EP_DEFAULTS[ep].qa) {
          const f = Math.round(sec * args.fps);
          const buf = await captureFrameBuf(page, cdp, f, args.fps, "png");
          fs.writeFileSync(path.join(outDir, `${ep}_${sec.toFixed(2).padStart(4, "0")}s.png`), buf);
        }
        await page.close();
      }
      console.log(`Captured 20 pre-render QA stills across ep2..ep6 in ${outDir}`);
      return;
    }

    const total = args.endFrame - args.startFrame;
    const { page, cdp } = await createPage(browser, url, args.ep, coords);
    const outPath = path.resolve(__dirname, args.out);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });

    const ff = spawn("ffmpeg", [
      "-y", "-hide_banner", "-loglevel", "warning",
      "-f", "image2pipe", "-vcodec", "mjpeg", "-r", String(args.fps),
      "-i", "pipe:0",
      "-c:v", "libx264", "-profile:v", "high",
      "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p",
      outPath,
    ], { stdio: ["pipe", "inherit", "inherit"] });

    const t0 = Date.now();
    for (let f = args.startFrame; f < args.endFrame; f++) {
      const buf = await captureFrameBuf(page, cdp, f, args.fps, "jpeg");
      if (!ff.stdin.write(buf)) {
        await new Promise((res) => ff.stdin.once("drain", res));
      }
      const done = f - args.startFrame + 1;
      if (done % 120 === 0 || done === total) {
        const dt = (Date.now() - t0) / 1000;
        console.log(`[${args.ep}] ${done}/${total} frames (${(done / Math.max(0.1, dt)).toFixed(2)} fps, ${dt.toFixed(1)}s)`);
      }
    }

    ff.stdin.end();
    const exitCode = await new Promise((res) => ff.on("close", res));
    if (exitCode !== 0) throw new Error(`FFmpeg exited with code ${exitCode}`);
    console.log(`[${args.ep}] Render complete: ${outPath}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
