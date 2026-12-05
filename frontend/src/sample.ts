export const cases = [
 {title:"Text lookup", question:"The registration fee is ₹500 per team. What is the registration fee?", files:[]},
 {title:"Policy lookup", question:"What submission deadline does the policy specify?",files:["policy.pdf"]},
 {title:"Policy + amendment",question:"What deadline does the PDF specify, and does the recording change it for final-year teams?",files:["policy.pdf","amendment.wav"]}
];
export const modules=["Resources","Intake","Intent","Estimates","Routing","Planning","Verification"];
export type NodeSpec={id:string,label:string,kind?:string,depends_on?:string[]};
export type Envelope={seq:number,type:string,node_id?:string|null,data:Record<string,any>};
export function sample(index:number){
 const preset=cases[index];
 const nodes:NodeSpec[]=index===0?[{id:"answer",label:"Answer query",kind:"Inference"}]:[
 {id:"policy",label:"Retrieve policy",kind:"Document"},
 ...(index===2?[{id:"audio",label:"Transcribe audio",kind:"Speech"}]:[]),
 {id:"synthesis",label:"Compose answer",kind:"Inference",depends_on:index===2?["policy","audio"]:["policy"]},
 {id:"verify",label:"Check evidence",kind:"Verification",depends_on:["synthesis"]}];
 const evidence:any[]=index>0?[{id:"pdf-1",item_id:"policy.pdf",source:{type:"pdf",page:1},excerpt:"Teams must submit their project by December 10."}]:[];
 if(index===2)evidence.push({id:"audio-1",item_id:"amendment.wav",source:{type:"audio",start_ms:0,end_ms:8747},excerpt:"The submission deadline is extended to December fifteenth for final year teams only."});
 const answer=["The registration fee is ₹500 per team.","The policy sets December 10 as the submission deadline.","The policy sets December 10 as the submission deadline. The recording extends it to December 15 for final-year teams only."][index];
 const graph={revision:1,nodes,edges:nodes.flatMap(n=>(n.depends_on||[]).map(source=>({source,target:n.id})))};
 const outputs=[{device:"Sample CPU worker",telemetry:"Illustrative configuration"},{question:preset.question,files:preset.files},{task:preset.title,requires_evidence:index>0},{inputs:1+preset.files.length,method:"Sample estimate"},{strategy:index===2?"Independent evidence branches":index===1?"Page lookup":"Direct answer"},{tasks:nodes.length,revision:1},{verdict:"Supported",references:evidence.map(e=>e.id)}];
 const events:Envelope[]=[];
 function emit(type:string,data:any,node_id?:string){events.push({seq:events.length+1,type,node_id,data})}
 outputs.slice(0,6).forEach((output,i)=>emit("module.output",{module:i+1,output}));
 emit("graph.updated",graph);
 const routes=nodes.map(n=>({node_id:n.id,device:"CPU",reason:n.id==="audio"?"Speech worker available":n.id==="policy"?"Page-linked policy evidence required":"Compatible worker available"}));
 // Illustrative timings only. The PDF and audio branches overlap.
 const times=nodes.map(n=>({id:n.id,start:n.id==="synthesis"?(index===2?820:420):n.id==="verify"?(index===2?1300:890):100,
 duration:n.id==="audio"?720:n.id==="policy"?320:n.id==="verify"?140:470}));
 const transitions=times.flatMap((t,i)=>[{time:t.start,type:"node.started",i},{time:t.start+t.duration,type:"node.completed",i}]).sort((a,b)=>a.time-b.time);
 for(const t of transitions){const n=nodes[t.i];if(t.type==="node.started")emit("node.route_selected",routes[t.i],n.id);emit(t.type,{elapsed_ms:t.time},n.id)}
 emit("module.output",{module:7,output:outputs[6]});emit("run.finished",{status:"completed"});
 return {events,result:{run_id:"sample-"+index,status:"completed",question:preset.question,answer:{text:answer,evidence_ids:evidence.map(e=>e.id)},evidence,trace:{graph,resource_decisions:routes,confidence_checks:[outputs[6]],retries:[],escalations:[],baseline_results:null}}}
}

