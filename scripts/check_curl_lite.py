from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 for mode in ['failure','loss','low']:
  b=pw.chromium.launch(channel='msedge',args=['--disable-webgl'] if mode=='failure' else ['--enable-unsafe-swiftshader'])
  p=b.new_page(viewport=dict(width=360,height=810))
  p.on('pageerror',lambda e: print('ERROR',e))
  p.set_default_timeout(7000)
  if mode=='low':p.add_init_script("Object.defineProperty(navigator,'deviceMemory',{value:2})")
  p.goto('http://localhost:5193/#/workout/exercise/bicep_curl')
  demo=p.locator('.curl-demo')
  def click(label):demo.get_by_text(label,exact=True).click()
  click('顶峰')
  if mode=='loss':
   demo.locator('canvas').evaluate("c=>c.getContext('webgl2').getExtension('WEBGL_lose_context').loseContext()")
  demo.locator('.lite image').wait_for()
  assert demo.locator('aside b').inner_text()=='38°'
  p.wait_for_timeout(350)
  Path('release/android/lite-v3').mkdir(exist_ok=True)
  demo.screenshot(path=f'release/android/lite-v3/{mode}.png')
  click('全屏')
  click('复位')
  assert demo.locator('aside b').inner_text()=='169°'
  demo.screenshot(path='release/android/lite-v3/start.png')
  click('上举')
  click('播放')
  p.wait_for_timeout(750)
  click('暂停')
  print(mode,demo.locator('aside b').inner_text())
  click('退出全屏')
  if mode=='loss':
   click('尝试 3D')
   demo.locator('canvas').wait_for()
   click('轻量模式')
   assert demo.locator('canvas').count()==0
  if mode=='low':
   p.evaluate("""async () => {
     const {createApp,ref,h}=await import(performance.getEntriesByType('resource').find(e=>e.name.includes('/deps/vue.js?')).name)
     const {default:Demo}=await import('/src/mobile/CurlDemo.vue')
     const target=document.createElement('div')
     target.id='sync-check'
     document.body.append(target)
     window.input=ref(0)
     createApp({render:()=>h(Demo,{frameTime:window.input.value})}).mount(target)
   }""")
   sync=p.locator('#sync-check')
   sync.locator('aside').wait_for()
   assert not sync.locator('.play').count()
   for t,v in [(0,169),(2000,38),(2400,38),(4100,169)]:
    p.evaluate('t=>window.input.value=t',t)
    assert sync.locator('aside b').inner_text()==str(v)+'°'
   print('synchronized OK')
  b.close()