const talk=document.getElementById('talk'), indicator=document.getElementById('voiceStatus')
let current=null
function endVoice(session,message='Mic off'){
  if(current!==session)return
  current=null
  clearTimeout(session.timer)
  session.stream?.getTracks().forEach(track=>track.stop())
  session.socket?.close()
  session.ctx?.close()
  talk.textContent='Start voice'
  talk.classList.remove('active')
  indicator.textContent=message
}
talk.onclick=async()=>{
  if(current)return endVoice(current)
  const s=current={queue:new Set(),next:0}
  talk.textContent='End voice'
  talk.classList.add('active')
  indicator.textContent='Allow microphone…'
  try{
    const ctx=s.ctx=new AudioContext({sampleRate:24000})
    await ctx.resume()
    if(current!==s)return
    const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:false}})
    if(current!==s){stream.getTracks().forEach(t=>t.stop());return}
    s.stream=stream
    stream.getAudioTracks()[0].onended=()=>endVoice(s)
    indicator.textContent='Connecting…'
    await ctx.audioWorklet.addModule('/pcm.js')
    if(current!==s)return
    const input=ctx.createMediaStreamSource(stream),node=new AudioWorkletNode(ctx,'mic')
    const ws=s.socket=new WebSocket('ws://127.0.0.1:18894/voice')
    ws.binaryType='arraybuffer'
    s.timer=setTimeout(()=>endVoice(s,'Connection timed out'),18000)
    ws.onclose=()=>endVoice(s,s.error||'Voice disconnected')
    node.port.onmessage=({data})=>{
      if(ws.readyState===1&&ws.bufferedAmount<96000)ws.send(data)
    }
    ws.onmessage=({data})=>{
      if(s!==current)return
      if(typeof data==='string'){
        const {status}=JSON.parse(data)
        indicator.textContent=status
        if(status==='Listening'&&!s.ready){
          clearTimeout(s.timer)
          input.connect(node).connect(ctx.destination)
          s.ready=true
        }
        if(status==='Thinking'){
          for(const source of s.queue)source.stop()
          s.queue.clear()
          s.next=0
        }
        if(status.startsWith('Voice'))s.error=status
        return
      }
      const pcm=new Int16Array(data)
      const buffer=ctx.createBuffer(1,pcm.length,24000)
      buffer.copyToChannel(Float32Array.from(pcm,x=>x/32768),0)
      const source=ctx.createBufferSource()
      source.buffer=buffer
      source.connect(ctx.destination)
      s.queue.add(source)
      source.onended=()=>s.queue.delete(source)
      s.next=Math.max(ctx.currentTime,s.next)
      source.start(s.next)
      s.next+=buffer.duration
    }
  }catch(e){
    endVoice(s,e.name==='NotAllowedError'?'Mic blocked · allow in browser':'Mic unavailable · try Chrome')
  }
}
window.addEventListener('pagehide',()=>{if(current)endVoice(current)})
