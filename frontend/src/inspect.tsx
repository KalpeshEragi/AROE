import React from "react";

function title(key: string) {
  return key.replaceAll("_", " ");
}

export function Readout({value}: {value: unknown}) {
  if (value === null || value === undefined) return <span className="muted">Awaiting engine output.</span>;
  if (Array.isArray(value)) {
    if (!value.length) return <span className="muted">None reported.</span>;
    return <div className="read-list">{value.map((entry,i)=><div key={i}><Readout value={entry}/></div>)}</div>;
  }
  if (typeof value === "object") {
    return <dl className="readout">{Object.entries(value).map(([key,entry])=><div key={key}>
      <dt>{title(key)}</dt><dd>{entry !== null && typeof entry === "object"
        ? <details><summary>Inspect {Array.isArray(entry)?entry.length+" items":"details"}</summary><Readout value={entry}/></details>
        : <Readout value={entry}/>}</dd>
    </div>)}</dl>;
  }
  return <span>{String(value)}</span>;
}

