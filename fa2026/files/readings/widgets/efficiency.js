/* Handout 24: explicit accounting models, not measured hardware performance. */
(function () {
'use strict';
const id = x => document.getElementById(x);
const metrics = rows => '<div class="ef-metrics">' + rows.map(([label, value]) => '<div><span>' + label + '</span><strong>' + value + '</strong></div>').join('') + '</div>';
function roofPlot(compute, bandwidth, intensity) {
    const width = Math.max(260, Math.min(640, id('roof-plot').clientWidth || 640)), height = 300, left = 60, right = 18, top = 18, bottom = 50;
    const x = v => left + (Math.log2(v) + 3) / 13 * (width - left - right);
    const y = v => top + (9 - Math.log2(v)) / 13 * (height - top - bottom);
    let svg = '<svg viewBox="0 0 '+width+' 300" role="img" aria-label="Logarithmic roofline graph: throughput ceiling in TFLOP per second versus FLOPs per byte"><title>Projection roofline ceiling</title>';
    for (const val of (width < 400 ? [1, 16, 1024] : [1, 4, 16, 64, 256, 1024])) svg += '<path d="M' + x(val) + ' ' + top + ' V' + (height-bottom) + '" stroke="#e0e4e9" fill="none"/><text x="' + x(val) + '" y="' + (height-bottom+19) + '" text-anchor="middle">' + val + '</text>';
    for (const val of [.25, 1, 4, 16, 64, 256]) svg += '<path d="M' + left + ' ' + y(val) + ' H' + (width-right) + '" stroke="#e0e4e9" fill="none"/><text x="' + (left-8) + '" y="' + (y(val)+4) + '" text-anchor="end">' + val + '</text>';
    const rates = Array.from({length: 150}, (_, i) => {const I = 2**(-3 + 13*i/149); return [I, Math.min(compute, bandwidth*I)];});
    svg += '<path d="' + rates.map(([i,v],n) => (n?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ') + '" fill="none" stroke="#002d72" stroke-width="3"/>';
    const rate = Math.min(compute, bandwidth*intensity);
    svg += '<circle cx="'+x(intensity)+'" cy="'+y(rate)+'" r="6" fill="#ae5700"/><text x="'+(x(intensity)+(x(intensity)>width-90?-10:10))+'" y="'+(y(rate)+18)+'" text-anchor="'+(x(intensity)>width-90?'end':'start')+'" fill="#8c4400">Selected I</text>';
    svg += '<text x="'+(width/2)+'" y="295" text-anchor="middle">Intensity (FLOPs/byte) · log scale</text><text transform="translate(15 150) rotate(-90)" text-anchor="middle">TFLOP/s ceiling · log scale</text></svg>';
    return svg;
}
function updateRoof() {
    const t=Number(id('roof-tokens').value),compute=Number(id('roof-compute').value),bandwidth=Number(id('roof-bandwidth').value);
    const flops=2*t*1024**2, bytes=2*(1024**2+2*t*1024), intensity=flops/bytes;
    const tc=flops/(compute*1e12),tb=bytes/(bandwidth*1e12),rate=Math.min(compute,bandwidth*intensity);
    const results=id('roof-results');
    results.dataset.values=JSON.stringify({flops,bytes,intensity,tc,tb,rate});
    results.innerHTML=metrics([['Arithmetic intensity',intensity.toFixed(3)+' FLOPs/byte'],['Crossover C / β',(compute/bandwidth).toFixed(1)+' FLOPs/byte'],['Compute / HBM time bounds',(tc*1e6).toFixed(3)+' / '+(tb*1e6).toFixed(3)+' µs'],['Lower time bound',(Math.max(tc,tb)*1e6).toFixed(3)+' µs · '+(tc>=tb?'compute':'bandwidth')]]);
    id('roof-plot').innerHTML=roofPlot(compute,bandwidth,intensity);
}
function updateCache() {
    const batch=Number(id('cache-batch').value),n=Number(id('cache-length').value),family=id('cache-family').value,policy=id('cache-policy').value,w=Number(id('cache-window').value);
    const kept=policy==='full'?n:Math.min(n,w+(policy==='sinks'?4:0));
    const elements=family==='mla'?512+64:2*Number(family)*128;
    const bytes=batch*32*kept*elements*2, baseline=batch*32*n*(2*32*128)*2, ratio=baseline/bytes;
    const readMs=bytes/1e9; // 1 TB/s * 1 ms = 1 GB (decimal).
    const results=id('cache-results');
    results.dataset.values=JSON.stringify({batch,n,kept,elements,bytes,baseline,ratio,readMs});
    results.innerHTML=metrics([['Unique positions per sequence',String(kept)],['Logical KV payload',(bytes/2**20).toFixed(2)+' MiB'],['Full MHA / selected payload',ratio.toFixed(3)+'×'],['Single-read KV bound at 1 TB/s',readMs.toFixed(3)+' ms']]);
    id('cache-bars').innerHTML=[['Full MHA',baseline],['Selected',bytes]].map(([label,size])=>'<div class="ef-bar-row"><span>'+label+'</span><div class="ef-track"><div style="width:'+(100*size/baseline)+'%"></div></div><span>'+(size/2**30).toFixed(3)+' GiB</span></div>').join('');
    id('cache-window').disabled=policy==='full';
    const recent=Math.max(0,n-w);
    id('cache-positions').textContent=policy==='full'?'Accessible indices: 0–'+(n-1)+'.':policy==='window'?'Accessible indices: '+recent+'–'+(n-1)+'.':'Accessible indices: union of 0–'+(Math.min(4,n)-1)+' and '+recent+'–'+(n-1)+'. Overlap is counted once.';
}
// A model call computes K/V; sampling reads logits without a new model call.
let genAction = 0;
function updateGeneration() {
    const target = Number(id('gen-length').value);
    const calls = Math.ceil(genAction/2), sampled = Math.floor(genAction/2);
    const generatedCached = Math.max(0, calls-1), finished = genAction === 2*target;
    const cacheCount = calls ? 3+generatedCached : 0;
    const token = (label, kind, note) => '<span class="ef-gen-token '+kind+'"><strong>'+label+'</strong><small>'+note+'</small></span>';
    id('gen-cache').innerHTML = calls ? [1,2,3].map(i=>token('p'+i,'ef-gen-cached','Prompt K/V')).join('') + Array.from({length:generatedCached},(_,i)=>token('y'+(i+1),'ef-gen-cached','Output K/V')).join('') : '<p class="w-note">Empty: the prompt has not been processed yet.</p>';
    id('gen-output').innerHTML = Array.from({length:target},(_,i)=> {
        const j=i+1, kind=j<=generatedCached?'ef-gen-cached':j<=sampled?'ef-gen-pending':'ef-gen-future';
        return token('y'+j,kind,j<=generatedCached?'In K/V':j<=sampled?'Sampled; no K/V':'Not sampled');
    }).join('');
    let status;
    if (!genAction) status='Start by processing the prompt. Before prefill, no prompt K/V or next-token logits have been computed.';
    else if (finished) status='Stopped after sampling y'+target+'. The final sample is outside the cache: no further model call has processed it. '+target+' output tokens required '+calls+' model calls.';
    else if (genAction%2) status=(calls===1?'Prefill processed the prompt.':'The model processed y'+(calls-1)+'.')+' K/V now covers '+cacheCount+' tokens. The current logits can be used to sample y'+(sampled+1)+'. Predict: will sampling increase the cache?';
    else status='Sampled y'+sampled+' from the current logits. The cache did not grow. Process y'+sampled+' in the next model call to compute its K/V and the logits for y'+(sampled+1)+'.';
    id('gen-status').textContent=status;
    id('gen-process').textContent=finished?'No further model call':calls?'Process y'+sampled:'Run prefill';
    id('gen-process').disabled=finished||genAction%2===1;
    id('gen-sample').textContent=finished?'Generation stopped':'Sample y'+(sampled+1);
    id('gen-sample').disabled=finished||genAction%2===0;
    id('gen-back').disabled=genAction===0;id('gen-reset').disabled=genAction===0;
    id('gen-results').dataset.values=JSON.stringify({action:genAction,target,calls,sampled,generatedCached,cacheCount,finished});
    id('gen-results').innerHTML=metrics([['Model calls',calls],['Outputs sampled',sampled+' / '+target],['Tokens with K/V',cacheCount]]);
}
id('gen-process').addEventListener('click',()=>{genAction++;updateGeneration()});
id('gen-sample').addEventListener('click',()=>{genAction++;updateGeneration()});
id('gen-back').addEventListener('click',()=>{genAction--;updateGeneration()});
id('gen-reset').addEventListener('click',()=>{genAction=0;updateGeneration()});
id('gen-length').addEventListener('input',()=>{genAction=0;updateGeneration()});
id('generation-summary24').open=false;
updateGeneration();
['roof-tokens','roof-compute','roof-bandwidth'].forEach(x=>id(x).addEventListener('input',updateRoof));
['cache-batch','cache-length','cache-family','cache-policy','cache-window'].forEach(x=>id(x).addEventListener('input',updateCache));
updateRoof();updateCache();window.addEventListener('resize', updateRoof);
})();
