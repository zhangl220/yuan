from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('release/android/compare-v3')
out.mkdir(exist_ok=True,parents=True)
with sync_playwright() as pw:
 for lite in [False,True]:
  b=pw.chromium.launch(channel='msedge',args=['--disable-webgl'] if lite else ['--enable-unsafe-swiftshader'])
  p=b.new_page(viewport=dict(width=320,height=800))
  p.set_default_timeout(8000)
  p.on('pageerror',lambda e: print('ERROR',e))
  p.goto('http://localhost:5193/#/workout/exercise/bicep_curl')
  c=p.locator('.curl-demo')
  def click(text): c.get_by_role('button',name=text,exact=True).click()
  click('下放')
  click('对照')
  for name,stop in [('lift',2000),('return',4100)]:
   if name=='return':click('提前回举')
   c.get_by_role('button',name='播放',exact=True).wait_for()
   assert int(c.locator('input').input_value())==stop
   print(lite,name,c.locator('.pose b').all_text_contents())
   assert p.evaluate('document.documentElement.scrollWidth')<=320
   c.screenshot(path=str(out/(name+str(lite)+'.png')))
  click('全屏')
  c.locator('select').select_option('0.5')
  c.locator('input').fill('3300')
  click('看差异')
  click('播放')
  c.get_by_role('button',name='重播',exact=True).wait_for()
  click('退出对照')
  assert c.locator('input').input_value()=='2400'
  c.locator('.viewport image' if lite else 'canvas').wait_for()
  click('退出全屏')
  b.close()