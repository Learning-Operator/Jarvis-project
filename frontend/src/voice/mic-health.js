// Track capture interruptions independently from transcription/model errors.
export function watchMicrophone({context,track,node,onState,onDisconnected,lastAudioAt=()=>Date.now(),now=()=>Date.now(),page=globalThis.document}) {
  let closed=false,reported=false,resuming=false,muteTimer;
  const visible=()=>!page || page.visibilityState!=="hidden";
  const disconnected=(message)=>{if(!closed && !reported){reported=true;onDisconnected?.(message);}};
  const resume=async()=>{
    if(closed || resuming || !visible() || !["suspended","interrupted"].includes(context.state)) return;
    resuming=true;
    try {await context.resume();if(!closed) onState?.(context.state);}
    catch {if(!closed) onState?.("suspended");}
    finally {resuming=false;}
  };
  const state=()=>{
    if(closed)return;
    onState?.(context.state);
    if(context.state==="closed")disconnected("Microphone audio stopped.");
    else void resume();
  };
  const ended=()=>disconnected("Microphone disconnected.");
  const muted=()=>{
    if(closed)return;onState?.("muted");clearTimeout(muteTimer);
    muteTimer=setTimeout(()=>{if(track.muted && visible()) disconnected("Microphone capture was interrupted.");},2500);
  };
  const unmuted=()=>{clearTimeout(muteTimer);if(!closed)onState?.(context.state);};
  const failed=()=>disconnected("Microphone audio processing stopped.");
  track.addEventListener("ended",ended);track.addEventListener("mute",muted);track.addEventListener("unmute",unmuted);
  context.addEventListener("statechange",state);node.addEventListener("processorerror",failed);
  page?.addEventListener("visibilitychange",resume);page?.addEventListener("pointerdown",resume);
  const watchdog=setInterval(()=>{
    if(closed || !visible())return;
    if(track.readyState==="ended")ended();
    else if(["suspended","interrupted"].includes(context.state))void resume();
    else if(context.state==="running" && !track.muted && now()-lastAudioAt()>6000)failed();
  },2000);
  return ()=>{
    closed=true;clearInterval(watchdog);clearTimeout(muteTimer);
    track.removeEventListener("ended",ended);track.removeEventListener("mute",muted);track.removeEventListener("unmute",unmuted);
    context.removeEventListener("statechange",state);node.removeEventListener("processorerror",failed);
    page?.removeEventListener("visibilitychange",resume);page?.removeEventListener("pointerdown",resume);
  };
}
