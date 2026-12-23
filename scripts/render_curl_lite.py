"""Bake the live teaching model. Start frontend Vite first, then pass its URL."""
import base64
import io
import json
from pathlib import Path
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1] / 'frontend/src/mobile'


def bake(url):
    atlas = Image.new('RGBA', (2520, 3360))
    frames = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", args=["--enable-unsafe-swiftshader"])
        page = browser.new_page()
        page.goto(url)
        page.evaluate("""async () => {
          const {createCurlScene} = await import('/src/mobile/curl-scene.mjs')
          const {curlPhases} = await import('/src/mobile/curl-demo.mjs')
          const host = document.createElement('div')
          host.style.cssText='position:fixed;width:420px;height:560px;top:0;left:0'
          document.body.append(host)
          const scene = await createCurlScene(host,()=>{throw Error('context lost')})
          window.capture = i => {
            let overlay
            const time = curlPhases[1].at + (curlPhases[2].at-curlPhases[1].at)*i/35
            scene.render({time,yaw:60,skeleton:false,muscle:true,paint:v=>overlay=v})
            return [host.querySelector('canvas').toDataURL(),overlay]
          }
        }""")
        for i in range(36):
            png, overlay = page.evaluate("i=>window.capture(i)", i)
            tile = Image.open(io.BytesIO(base64.b64decode(png.split(',')[1])))
            assert tile.size == (420, 560) and tile.getbbox()
            atlas.paste(tile, (i % 6 * 420, i // 6 * 560))
            for key in ('arc','path'):
                overlay[key] = ' '.join(','.join(f'{float(x):.1f}' for x in pair.split(',')) for pair in overlay[key].split())
            frames.append(overlay)
        browser.close()
    angles = [frame['angle'] for frame in frames]
    print(angles)
    assert angles[0] >= 160 and angles[-1] <= 40 and angles == sorted(angles, reverse=True)
    atlas.save(ROOT / 'curl-lite.webp', quality=88, method=5)
    (ROOT / 'curl-lite.json').write_text(json.dumps(frames, separators=(',', ':')), encoding='utf8')


if __name__ == '__main__':
    bake(sys.argv[1])
