"""Capture just the idle model canvas in a foreground Android debug WebView.

Usage: python scripts/qa_digital_turntable.py PORT OUTPUT_FOLDER
Use adb forward tcp:0 localabstract:webview_devtools_remote_<digital app pid>.
No navigation, camera access, device screenshots or video track reads.
"""
import argparse
import base64
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

CAPTURE = r"""
async c=>{
  const safe=()=>!document.hidden && document.body.dataset.mobilePanel==='model'
      && document.body.dataset.live==='false' && !document.querySelector('video')?.srcObject
      && c.isConnected;
  if(!safe()) throw Error('Inactive or live');
  const wait=ms=>new Promise(done=>setTimeout(done,ms));
  const frame=()=>new Promise(done=>requestAnimationFrame(done));
  const click=id=>{
    if(!safe()) throw Error('View changed');
    document.getElementById(id).click();
  };
  const stills={};
  const state=()=>document.querySelector('input[name=sex]:checked')?.value ||
    document.getElementById('model-badge').textContent;
  const model=state();
  for(const [name,view] of Object.entries({front:'face-view',side:'side-view',
        oblique:'angle-view',portrait:'portrait-view',curl:'preview-curl'})){
    if(name==='portrait')click('face-view');
    if(name==='curl')click('reset-view');
    click(view);
    await wait(name==='curl'?1710:250);
    await frame();
    if(!safe()||state()!==model)throw Error('View changed');
    stills[name]=c.toDataURL();
  }
  click('preview-curl');
  click('reset-view');
  const result={model,stills,size:[c.width,c.height]};
  if(!window.MediaRecorder||!c.captureStream)return result;
  const stream=c.captureStream(24),chunks=[];
  try{
    const recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:2500000});
    recorder.ondataavailable=e=>chunks.push(e.data);
    const done=new Promise(resolve=>recorder.onstop=resolve);
    recorder.start();
    for(const view of ['face-view','angle-view','side-view','preview-curl']){
      click(view);
      await wait(view==='preview-curl'?3650:850);
    }
    recorder.stop();
    await done;
    click('preview-curl');
    click('reset-view');
    result.movie=await new Promise(ok=>{
      const reader=new FileReader();reader.onload=()=>ok(reader.result);
      reader.readAsDataURL(new Blob(chunks,{type:'video/webm'}));
    });
  } catch(e){result.recordingError=e.message}
  finally{stream.getTracks().forEach(t=>t.stop())}
  if(!safe()) throw Error('View changed');
  return result
}
"""

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port",type=int)
    parser.add_argument("out",type=Path)
    parser.add_argument("--wait",type=int,default=0)
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp(f"http://127.0.0.1:{args.port}",timeout=6000)
        page=browser.contexts[0].pages[0]
        page.set_default_timeout(3000)
        selector="body[data-mobile-panel=model][data-live=false] #stage canvas"
        def available():
            return page.url=="https://localhost/#/workout/digital" and page.evaluate(
                "!document.hidden && !document.querySelector('dialog[open]')") and page.frame_locator("iframe").locator(selector).is_visible()
        end=time.monotonic()+args.wait
        while True:
            if available():
                page.wait_for_timeout(1800)
                if available():
                    break
            if time.monotonic()>=end:
                raise SystemExit("No foreground idle model")
            page.wait_for_timeout(1200)
        result=page.frame_locator("iframe").locator(selector).evaluate(CAPTURE,timeout=22000)
        args.out.mkdir(exist_ok=True,parents=True)
        stills=result.pop("stills")
        for name,data in stills.items():
            (args.out/(name+".png")).write_bytes(base64.b64decode(data.split(",")[1]))
        video=result.pop("movie",None)
        if video:
            (args.out/"views.webm").write_bytes(base64.b64decode(video.split(",")[1]))
        result["views"]=list(stills)
        result["recorded"]=bool(video)
        (args.out/"device-model.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(result)

if __name__=="__main__":
    main()
