class Mic extends AudioWorkletProcessor {
  constructor(){
    super()
    this.frame=new Int16Array(1200)
    this.index=0
  }
  process(inputs){
    const channel=inputs[0][0]
    if(channel) for(const sample of channel){
      this.frame[this.index++]=Math.max(-32768,Math.min(32767,Math.round(sample*32768)))
      if(this.index===this.frame.length){
        this.port.postMessage(this.frame.buffer)
        this.index=0
      }
    }
    return true
  }
}
registerProcessor('mic',Mic)
