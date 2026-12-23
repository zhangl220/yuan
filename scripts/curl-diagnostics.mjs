// Optical marker diagnostics only. Wrist excursions are NOT human labels.
export function wristCycles(samples) {
  const events = []
  let low, peak, prior
  for (const {ms, drop} of samples) {
    if (!Number.isFinite(drop) || ms-prior>100) {
      low = peak = undefined
    }
    prior = ms
    if (!Number.isFinite(drop)) continue
    if (drop >= 440) {
      if (peak && ms-low >= 650) events.push({begin:low, peak:peak.ms, end:ms})
      low = ms
      peak = undefined
    } else if (low != null && drop <= 230 && (!peak || drop<peak.drop)) {
      peak = {drop,ms}
    }
  }
  return events
}

// Freeze the first stable window. Only subsequent samples may use its value.
export function calibration(samples) {
  let window = []
  for (const {ms,angle} of samples) {
    if (!Number.isFinite(angle) || angle<140 || ms-window.at(-1)?.ms>100) window=[]
    if (!Number.isFinite(angle) || angle<140) continue
    window.push({ms,angle})
    while (window.length>1 && window[1].ms<=ms-250) window.shift()
    if (ms-window[0].ms<250) continue
    const angles = window.map(s=>s.angle)
    if (Math.max(...angles)-Math.min(...angles)>5) continue
    const baseline=angles.sort((a,b)=>a-b)[Math.floor(angles.length/2)]
    return {ms, baseline:+baseline.toFixed(2), startMin:Math.max(140,Math.min(160,Math.round(baseline)-8))}
  }
  return null
}

export function matchEvents(events, reps) {
  // One-to-one, monotone. Compare turns rather than trusting a total count.
  const pairs=[]
  let i=0,j=0
  while(i<events.length && j<reps.length) {
    const delay=reps[j].bottom-events[i].peak
    if (delay < -500) j++
    else if (delay > 500) i++
    else pairs.push({event:i++,rep:j++,delay})
  }
  return pairs
}

export function diagnose(events, samples, trial) {
  const pairs=matchEvents(events,trial.reps)
  const missed=[]
  events.forEach((event,i)=>{
    if (pairs.some(p=>p.event===i)) return
    const {begin, end}=event
    const frames=samples.filter(s=>s.ms>=begin && s.ms<=end)
    const interruptions=trial.interruptions.filter(e=>e.time_ms>=begin && e.time_ms<=end+200)
    missed.push({event:i,missing:frames.filter(s=>s.angle==null).length,
      interruptions:interruptions.map(e=>e.code),
      startObserved:samples.some(s=>s.ms>=begin-1000 && s.ms<=begin && s.angle>=160),
      returnObserved:samples.some(s=>s.ms>=end && s.ms<=end+1000 && s.angle>=160)})
  })
  return {pairs,missed}
}
