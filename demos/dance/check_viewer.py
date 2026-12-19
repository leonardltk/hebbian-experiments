"""One isolated, offline headless Chrome pass over review.html and its local movies."""

import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CHECK = """
(async function() {
 const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
 const waitFor=async fn=>{for(let n=0;n<2000;n++){if(fn())return;await delay(4)}throw Error('video load or seek timed out')};
 try {
   const log=[];
   for (const [run,seconds,size] of [['show',12,9],['reference',12,9],['alternate',8,6]]) {
     const prev=video.currentTime;
     document.querySelector('[data-run='+run+']').click();
     await waitFor(()=>video.readyState>=1 && video.currentSrc.endsWith('/'+run+'/preview.mp4'));
     if(run==='reference' && Math.abs(prev-video.currentTime)>.05)throw Error('did not preserve comet timestamp');
     if(video.duration!==seconds||list.children.length!==size)throw Error('wrong clip');
     document.querySelector('[data-speed="0.5"]').click();
     if(video.playbackRate!==.5)throw Error('speed');
     const row=list.children[2];row.click();
     if(Math.abs(video.currentTime-Number(row.dataset.time))>.04)throw Error('row sought to wrong time');
     log.push(run+' '+video.duration+' s, '+size+' rows, sought to '+video.currentTime.toFixed(3)+' s');
   }
   document.querySelector('[data-run=show]').click();
   await waitFor(()=>video.readyState>=1 && video.currentSrc.endsWith('/show/preview.mp4'));
   document.querySelector('[data-speed="1"]').click();
   document.title='PASS '+log.join(' | ');
 } catch(e){document.title='FAILED '+active+' '+e}
})();
"""
if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".viewer", dir=HERE) as tmp:
        root = Path(tmp)
        file = root / "check.html"
        html = (
            (HERE / "review.html")
            .read_text()
            .replace(
                '<meta charset="utf-8">', '<meta charset="utf-8"><base href="../">'
            )
        )
        file.write_text(html.replace("</script>", CHECK + "</script>"))
        args = [
            str(CHROME),
            "--headless",
            "--disable-background-networking",
            "--disable-sync",
            "--no-first-run",
            "--disable-component-update",
            "--disable-extensions",
            "--no-default-browser-check",
            "--disable-default-apps",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--use-mock-keychain",
            "--mute-audio",
            "--user-data-dir=" + str(root / "profile"),
            "--disable-breakpad",
            "--disable-crash-reporter",
            "--window-size=1460,980",
            "--virtual-time-budget=40000",
            "--dump-dom",
            "--screenshot=" + str(HERE / "artifacts/viewer.png"),
            file.as_uri(),
        ]
        result = subprocess.run(
            args,
            env={"HOME": tmp, "TMPDIR": tmp, "PATH": os.environ["PATH"]},
            timeout=35,
            capture_output=True,
            check=False,
        )
        if "<title>" in result.stdout.decode():
            print(result.stdout.decode().split("<title>")[1].split("</title>")[0])
        if result.returncode:
            print(result.stderr.decode()[:800])
            raise RuntimeError(result.stderr.decode()[-500:])
        status = result.stdout.decode().split("<title>")[1].split("</title>")[0]
        if not status.startswith("PASS "):
            raise ValueError(status)
        (HERE / "artifacts/viewer-check.log").write_text(status + "\n")
