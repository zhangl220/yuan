import { readFileSync } from 'node:fs'
import { createActionAnalyzer, ACTIONS } from '../frontend/src/features/motion/action-analysis.mjs'

import { wristCycles, calibration, diagnose, matchEvents } from './curl-diagnostics.mjs'

const rows = JSON.parse(readFileSync(0,'utf8'))
const sides = ['left','right']
const midpoint = (a,b) => a && b && a.map((x,i)=>(x+b[i])/2)
// TRC: mm, positive Z up. Retain Euclidean angles. Presence is binary,
// not measured MediaPipe confidence. No image coordinates are synthesized.
function frame(points, view) {
  const poseWorldLandmarks = Array(33).fill(null)
  sides.forEach((side,i)=>{
    if (view !== 'both' && view !== side) return
    const [shoulder,elbow,a,b,hip] = points.slice(i*5,i*5+5)
    const keypoints = [shoulder,elbow,midpoint(a,b),hip]
    keypoints.forEach((p,k)=>{
      if (!p) return
      const [x,y,z]=p
      poseWorldLandmarks[[11,13,15,23][k]+i] = {x:x/1000,y:-z/1000,z:y/1000,visibility:1}
    })
  })
  return {poseWorldLandmarks}
}

function replay(view, samples, fit) {
  const interruptions = [], reps = []
  const analyzer = createActionAnalyzer({exercise:'bicep_curl',cameraView:'side',
    onInterrupt:e=>interruptions.push(e)})
  let untracked=0, min=180, max=0, switches=0, previous=null
  for (const [index,seconds,points] of rows) {
    if (fit && seconds*1000 > fit.ms) ACTIONS.bicep_curl.startMin=fit.startMin
    const state=analyzer.update(frame(points,view), Math.round(seconds*1000))
    if (samples) {
      const offset=view==='left'?0:5
      const [shoulder,,a,b]=points.slice(offset,offset+4)
      const wrist=midpoint(a,b)
      samples.push({ms:Math.round(seconds*1000),angle:state.angleDeg ?? null,
        drop:shoulder && wrist ? shoulder[2]-wrist[2] : null})
    }
    if (!state.tracked) { untracked++; previous=null; continue }
    if (previous && previous!==state.activeSide) switches++
    previous=state.activeSide
    min=Math.min(min,state.angleDeg)
    max=Math.max(max,state.angleDeg)
    if (state.reps>reps.length) {
      const rep=state.lastRep
      reps.push({endFrame:index,side:state.activeSide,...rep.phase_times_ms,
        minDeg:+rep.metrics.min_angle_deg.toFixed(2),verdict:rep.verdict,errors:rep.errors.map(e=>e.code)})
    }
  }
  return {count:reps.length,passed:analyzer.snapshot().qualifiedReps,untracked,switches,
    range:untracked===rows.length ? null : [+min.toFixed(2),+max.toFixed(2)],interruptions,reps}
}
const gaps=[]
for(let i=1;i<rows.length;i++){
  const ms=Math.round((rows[i][1]-rows[i-1][1])*1000)
  if(ms>450) gaps.push({frame:rows[i][0],ms})
}
// Isolated command-line process only. No edits to production thresholds.
function evaluate(view) {
  const samples=[]
  const trial=replay(view,samples)
  const events=wristCycles(samples)
  const fit=calibration(samples)
  const original=ACTIONS.bicep_curl.startMin
  function test(startMin, candidate) {
    try {
      ACTIONS.bicep_curl.startMin=startMin
      const result=replay(view,null,candidate)
      return {count:result.count,turns:result.reps.map(r=>r.bottom),pairs:matchEvents(events,result.reps)}
    } finally { ACTIONS.bicep_curl.startMin=original }
  }
  if (process.argv.includes('--review')) trial.trace=samples.map(({ms,angle,drop})=>
    [ms, angle==null?null:+angle.toFixed(1), drop==null?null:Math.round(drop)])
  return {...trial,events, ...diagnose(events,samples,trial), fit,
    fixed150:test(150), fixed140:test(140), adaptive:test(original,fit)}
}
const {startMin,targetMax,driftMax}=ACTIONS.bicep_curl
const views={left:evaluate('left'),right:evaluate('right'),both:replay('both')}
const sensitivity=[150,140].map(startMin=>({startMin,counts:sides.map(s=>views[s]['fixed'+startMin].count)}))
console.log(JSON.stringify({gaps,thresholds:{startMin,targetMax,driftMax},sensitivity,views}))
