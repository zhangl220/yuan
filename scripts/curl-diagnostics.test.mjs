import test from 'node:test'
import assert from 'node:assert/strict'
import { wristCycles, calibration, matchEvents } from './curl-diagnostics.mjs'

test('wrist turns need a full return without missing markers or time gaps',()=>{
  const samples=[500,400,310,220,100,170,260,370,500].map((drop,i)=>({ms:i*100,drop}))
  assert.deepEqual(wristCycles(samples),[{begin:0,peak:400,end:800}])
  assert.deepEqual(wristCycles(samples.slice(0,-1)),[])
  assert.deepEqual(wristCycles(samples.filter(s=>s.ms!==300)),[])
  samples[5].drop=null
  assert.deepEqual(wristCycles(samples),[])
})

test('calibration freezes the first stable extension, ignores missing and short windows',()=>{
  const s=[145,155,149,null,156,155,157,156,178,178,178,178].map((angle,i)=>({ms:i*100,angle}))
  assert.equal(calibration(s.slice(0,7)),null)
  assert.deepEqual(calibration(s),{ms:700,baseline:156,startMin:148})
  assert.equal(calibration(s.slice(8)).startMin,160)
  assert.equal(calibration(s.map(t=>({...t,angle:140}))).startMin,140)
  assert.equal(calibration(s.map(t=>({...t,angle:132}))),null)
})

test('one repetition can never explain two wrist peaks',()=>{
  assert.deepEqual(matchEvents([{peak:500},{peak:1100},{peak:2200}],[{bottom:800},{bottom:2701}]),
    [{event:0,rep:0,delay:300}])
})
