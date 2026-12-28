#!/usr/bin/env node
/**
 * Deterministic 1920x1080 60fps Headless Chromium Motion-Graphics Renderer
 * Modes:
 *   node render.mjs --mode qa --qa-out ../work/qa/pre_render_qa.png
 *   node render.mjs --start-frame 0 --end-frame 915 --out ../work/chunk_01.mp4
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME_EXECUTABLE || "/usr/bin/google-chrome";

function parseArgs(argv) {
  const args = { mode: "chunk", startFrame: 0, endFrame: 3663, fps: 60, out: "../work/chunk.mp4", workers: 2 };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--mode") args.mode = argv[++i];
    else if (k === "--start-frame") args.startFrame = parseInt(argv[++i], 10);
    else if (k === "--end-frame") args.endFrame = parseInt(argv[++i], 10);
    else if (k === "--fps") args.fps = parseInt(argv[++i], 10);
    else if (k === "--out") args.out = argv[++i];
    else if (k === "--workers") args.workers = parseInt(argv[++i], 10);
  }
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

async function createPage(browser, baseUrl, coords) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
  await page.goto(baseUrl + "/", { waitUntil: "networkidle0" });
  await page.evaluate(async (c) => {
    await document.fonts.ready;
    window.__initMotion(c);
  }, coords);
  const cdp = await page.createCDPSession();
  return { page, cdp };
}

async function captureFrameBuf(page, cdp, frameIdx, fps, format = "jpeg") {
  await page.evaluate((f, r) => window.renderFrame(f, r), frameIdx, fps);
  const opts = format === "png"
    ? { format: "png", optimizeForSpeed: true }
    : { format: "jpeg", quality: 94, optimizeForSpeed: true };
  const { data } = await cdp.send("Page.captureScreenshot", opts);
  return Buffer.from(data, "base64");
}

async function main() {
  const args = parseArgs(process.argv);
  const coords = JSON.parse(fs.readFileSync(path.join(__dirname, "assets/ui_coords.json"), "utf-8"));
  const { server, url } = await startStaticServer(__dirname);

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: "new",
    protocolTimeout: 180000,
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--disable-dev-shm-usage",
      "--window-size=1920,1080",
      "--force-device-scale-factor=1",
      "--hide-scrollbars",
      "--disable-gpu",
      "--disable-software-rasterizer",
    ],
  });

  try {
    if (args.mode === "qa") {
      // Rapid pre-render visual QA across all 6 scenes & hero interactions
      const qaTimes = [
        1.2, 6.8, 9.6, 12.0, 16.5, 20.6,
        24.6, 28.0, 32.32, 34.4, 37.0, 40.8,
        41.78, 43.8, 47.4, 51.0, 56.0, 57.4,
        59.0, 60.20,
      ];
      const outDir = path.resolve(__dirname, "../work/qa/pre");
      fs.mkdirSync(outDir, { recursive: true });
      const { page, cdp } = await createPage(browser, url, coords);
      for (const sec of qaTimes) {
        const f = Math.round(sec * args.fps);
        const buf = await captureFrameBuf(page, cdp, f, args.fps, "png");
        fs.writeFileSync(path.join(outDir, `qa_${sec.toFixed(2).padStart(5, "0")}s.png`), buf);
      }
      console.log(`Captured ${qaTimes.length} pre-render QA stills in ${outDir}`);
      return;
    }

    // Parallel chunk renderer piping JPEG-96 frames directly into FFmpeg H.264
    const total = args.endFrame - args.startFrame;
    const nWorkers = Math.max(1, Math.min(args.workers, total));
    const workers = [];
    for (let w = 0; w < nWorkers; w++) {
      workers.push(await createPage(browser, url, coords));
    }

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
    // Batch frames in groups of nWorkers so output order is 100% deterministic!
    for (let f = args.startFrame; f < args.endFrame; f += nWorkers) {
      const batch = [];
      for (let k = 0; k < nWorkers && (f + k) < args.endFrame; k++) {
        const { page, cdp } = workers[k];
        batch.push(captureFrameBuf(page, cdp, f + k, args.fps, "jpeg"));
      }
      const bufs = await Promise.all(batch);
      for (const buf of bufs) {
        if (!ff.stdin.write(buf)) {
          await new Promise((res) => ff.stdin.once("drain", res));
        }
      }
      const done = Math.min(total, f + nWorkers - args.startFrame);
      if (done % 180 === 0 || done === total) {
        const dt = (Date.now() - t0) / 1000;
        console.log(`Rendered ${done}/${total} frames [${args.startFrame}..${args.endFrame}) (${(done / Math.max(0.1, dt)).toFixed(2)} fps, ${dt.toFixed(1)}s)`);
      }
    }

    ff.stdin.end();
    const exitCode = await new Promise((res) => ff.on("close", res));
    if (exitCode !== 0) throw new Error(`FFmpeg exited with code ${exitCode}`);
    console.log(`Chunk complete: ${outPath}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
