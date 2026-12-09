// Keep native detail without upscaling a camera that delivers fewer pixels.
export function captureSize(width,height,maxEdge=1920) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width<=0 || height<=0) return {width:0,height:0};
  const scale=Math.min(1,maxEdge/Math.max(width,height));
  return {width:Math.max(1,Math.round(width*scale)),height:Math.max(1,Math.round(height*scale))};
}

export async function focusCameraTrack(track) {
  try {
    if (!track?.getCapabilities || !track?.applyConstraints) return false;
    const capabilities=track.getCapabilities();
    const settings={};
    for (const name of ["focusMode","exposureMode","whiteBalanceMode"]) {
      if (Array.isArray(capabilities[name]) && capabilities[name].includes("continuous")) settings[name]="continuous";
    }
    if (!Object.keys(settings).length) return false;
    await track.applyConstraints({advanced:[settings]});
    return true;
  } catch {return false;}
}
