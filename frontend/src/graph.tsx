import React,{useState} from 'react';
import {Envelope,NodeSpec} from './sample';

export function Graph({graph,events,selected,select}:{graph:any,events:Envelope[],selected:string,select:(id:string)=>void}){
 const [zoom,setZoom]=useState(1);
 const nodes:NodeSpec[]=Array.isArray(graph)?graph:graph?.nodes||[];
 const rawEdges=graph?.edges||nodes.flatMap(n=>(n.depends_on||[]).map(source=>({source,target:n.id})));
 const edges=rawEdges.filter((e:any)=>nodes.some(n=>n.id===e.source)&&nodes.some(n=>n.id===e.target));
 const levels=new Map<string,number>();
 for(let pass=0;pass<nodes.length;pass++){for(const n of nodes){if(levels.has(n.id))continue;
 const parents=edges.filter((e:any)=>e.target===n.id);if(parents.every((e:any)=>levels.has(e.source)))levels.set(n.id,parents.length?1+Math.max(...parents.map((e:any)=>levels.get(e.source)!)):0)}}
 const cols:NodeSpec[][]=[];nodes.forEach(n=>(cols[levels.get(n.id)??0]??=[]).push(n));
 const width=Math.max(600,cols.length*202),height=Math.max(220,Math.max(1,...cols.map(c=>c.length))*98+36);
 const pos=new Map<string,{x:number,y:number}>();cols.forEach((col,i)=>col.forEach((n,j)=>pos.set(n.id,{x:(width-cols.length*202)/2+i*202+17,y:height/2+(j-(col.length-1)/2)*98-31})));
 return <div className="graphbox"><div className="graph-scroll">{nodes.length?<svg className="dag" style={{width:Math.max(100,zoom*100)+'%',minWidth:width*zoom,height:height*zoom}} viewBox={'0 0 '+width+' '+height} role="group" aria-label="Generated task graph">
 {edges.map((e:any)=>{const a=pos.get(e.source)!,b=pos.get(e.target)!;const x=a.x+165,y=a.y+31,xx=b.x,yy=b.y+31;return <path key={e.source+'-'+e.target} d={`M${x} ${y} C${(x+xx)/2} ${y},${(x+xx)/2} ${yy},${xx} ${yy}`} fill="none" stroke="#79a49a" strokeWidth="2"/>})}
 {nodes.map(n=>{const {x,y}=pos.get(n.id)!;const ev=events.filter(e=>e.node_id===n.id&&['node.started','node.completed','node.failed','node.queued','node.retrying'].includes(e.type)).at(-1);const state=ev?.type.split('.')[1]||'planned';
 return <g key={n.id} role="button" aria-label={n.label+', '+state} tabIndex={0} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(n.id)}}} onClick={()=>select(n.id)} className={'graph-node '+state} transform={`translate(${x} ${y})`}>
 <title>{n.label} · {state}</title><rect width="165" height="62" rx="9" fill={selected===n.id?'#e1f4eb':'#fff'} stroke={selected===n.id?'#2b7e65':'#cedcd6'} strokeWidth={selected===n.id?2:1.3}/><circle cx="15" cy="19" r="4" fill={state==='completed'?'#30866c':state==='started'?'#298dbe':state==='failed'?'#bf6142':'#ba9855'}/><text x="25" y="23" className="node-kind">{n.kind||'Task'} · {state}</text><text x="12" y="46" className="node-label">{(n.label||n.id).length>20?(n.label||n.id).slice(0,19)+'…':n.label||n.id}</text></g>})}</svg>:<div className="empty">Waiting for the engine’s task graph.</div>}</div>
 <div className="graph-tools"><small>DEPENDENCY VIEW</small><span/><button aria-label="Zoom out" onClick={()=>setZoom(Math.max(.65,zoom-.15))}>−</button><button aria-label="Reset zoom" onClick={()=>setZoom(1)}>{Math.round(zoom*100)}%</button><button aria-label="Zoom in" onClick={()=>setZoom(Math.min(2,zoom+.15))}>+</button></div></div>
}

