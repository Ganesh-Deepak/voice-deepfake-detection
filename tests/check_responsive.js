/* Responsive regression test: real Chromium, every page at 8 widths.

     python3 -m http.server 8791 --directory course &      (from the repo root)
     node tests/check_responsive.js                         (needs the playwright package)

   Fails if any page scrolls sideways (document wider than the viewport) at any
   width from 320px up, or if any page throws a script error. Offending elements
   (not inside a scrolling container) are listed to make the fix obvious. */
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..", "course");
const BASE = process.argv[2] || "http://127.0.0.1:8791";
const pages = ["index.html", ...fs.readdirSync(ROOT).filter(f => /^ch\d\d-.*\.html$/.test(f)).sort()];
const widths = [320, 375, 390, 430, 768, 1024, 1440, 1920];

(async () => {
  const browser = await chromium.launch();
  let bad = 0;
  const errs = [];
  for (const w of widths) {
    const ctx = await browser.newContext({ viewport: { width: w, height: 900 } });
    for (const p of pages) {
      const page = await ctx.newPage();
      page.on("pageerror", e => errs.push(`${p}@${w}: ${e.message}`));
      await page.goto(`${BASE}/${p}`, { waitUntil: "load" });
      await page.waitForTimeout(150);
      const r = await page.evaluate(() => {
        const W = document.documentElement.clientWidth, sw = document.documentElement.scrollWidth, offenders = [];
        if (sw > W + 1) {
          document.querySelectorAll("main *").forEach(el => {
            const b = el.getBoundingClientRect();
            if (b.right <= W + 1 || b.width === 0) return;
            for (let a = el.parentElement; a && a !== document.body; a = a.parentElement)
              if (/(auto|scroll|hidden)/.test(getComputedStyle(a).overflowX)) return;
            offenders.push(`${el.tagName}.${el.className} right=${Math.round(b.right)}`);
          });
        }
        return { W, sw, offenders: offenders.slice(0, 5) };
      });
      if (r.sw > r.W + 1) { bad++; console.log(`OVERFLOW ${p} @${w}px: ${r.sw} > ${r.W}`, r.offenders); }
      await page.close();
    }
    await ctx.close();
  }
  await browser.close();
  if (errs.length) console.log("SCRIPT ERRORS\n" + errs.slice(0, 20).join("\n"));
  const ok = !bad && !errs.length;
  console.log(ok ? `ALL ${pages.length * widths.length} page-widths fit, no script errors` : `${bad} overflowing page-widths, ${errs.length} script errors`);
  process.exit(ok ? 0 : 1);
})();
