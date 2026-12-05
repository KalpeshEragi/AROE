"""AROE developer API. Run from ai/ with the engine package installed."""
import asyncio
import hmac
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aroe.api.main import app

ROOT = Path(__file__).resolve().parents[1]


class Event(BaseModel):
    seq: int = Field(ge=1)
    type: str = Field(min_length=1)
    node_id: str | None = None
    data: dict[str, Any]


class Trace(BaseModel):
    graph: list[dict] | dict
    resource_decisions: list[dict]
    confidence_checks: list[dict]
    retries: list[dict]
    escalations: list[dict]
    baseline_results: dict | None


class Result(BaseModel):
    run_id: UUID
    status: Literal["completed", "partial", "failed"]
    answer: dict | None
    evidence: list[dict]
    trace: Trace


def engine_key(authorization: str = Header(default="")):
    key = os.getenv("AROE_ENGINE_TOKEN", "")
    if not key or not hmac.compare_digest(authorization.encode(), f"Bearer {key}".encode()):
        raise HTTPException(403, "Engine credentials required.")


def manifest(request, run_id):
    try:
        return request.app.state.run_store.load_manifest(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "Unknown run.")


def database(request):
    root = request.app.state.run_store.root
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "console.sqlite3", timeout=5)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS events (run TEXT, seq INTEGER, body TEXT,
            PRIMARY KEY(run, seq));
        CREATE TABLE IF NOT EXISTS results (run TEXT PRIMARY KEY, body TEXT);
    """)
    return db


def snapshot(request, run_id):
    accepted = manifest(request, run_id)
    with closing(database(request)) as db:
        row = db.execute("SELECT body FROM results WHERE run=?", (str(run_id),)).fetchone()
        active = db.execute("SELECT 1 FROM events WHERE run=? LIMIT 1", (str(run_id),)).fetchone()
    result = json.loads(row[0]) if row else {"status": "running" if active else "accepted",
        "answer": None, "evidence": [], "trace": None}
    return {**accepted.run.model_dump(mode="json"), "question": accepted.question, **result}


@app.get("/runs/{run_id}")
def get_run(run_id: UUID, request: Request):
    return snapshot(request, run_id)


@app.get("/runs/{run_id}/trace")
def get_trace(run_id: UUID, request: Request):
    return {"trace": snapshot(request, run_id)["trace"]}


@app.get("/runs/{run_id}/items/{item_id}")
def get_item(run_id: UUID, item_id: UUID, request: Request):
    accepted = manifest(request, run_id)
    for item in accepted.run.items:
        if item.item_id == item_id and item.category != "text":
            path = request.app.state.run_store.attachment_path(run_id, item_id)
            return FileResponse(path, media_type=item.format, filename=item.filename,
                                content_disposition_type="inline", headers={"X-Content-Type-Options":"nosniff"})
    raise HTTPException(404, "Unknown attachment.")


@app.post("/internal/runs/{run_id}/events", dependencies=[Depends(engine_key)])
def publish(run_id: UUID, event: Event, request: Request):
    manifest(request, run_id)
    key = str(run_id)
    with closing(database(request)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT body FROM events WHERE run=? AND seq=?", (key,event.seq)).fetchone()
        data = event.model_dump()
        if previous and json.loads(previous[0]) == data:
            return {"seq": event.seq}
        last = db.execute("SELECT MAX(seq) FROM events WHERE run=?", (key,)).fetchone()[0] or 0
        if previous or event.seq <= last or db.execute("SELECT 1 FROM results WHERE run=?", (key,)).fetchone():
            raise HTTPException(409, "Event sequence conflict or run already finished.")
        db.execute("INSERT INTO events VALUES (?,?,?)", (key,event.seq,json.dumps(data)))
    return {"seq": event.seq}


@app.put("/internal/runs/{run_id}/result", dependencies=[Depends(engine_key)])
def finish(run_id: UUID, result: Result, request: Request):
    manifest(request, run_id)
    if result.run_id != run_id:
        raise HTTPException(422, "Result belongs to a different run.")
    key = str(run_id)
    data = result.model_dump(mode="json")
    with closing(database(request)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT body FROM results WHERE run=?", (key,)).fetchone()
        if old:
            if json.loads(old[0]) != data:
                raise HTTPException(409, "A different result already exists.")
            return {"status":result.status}
        seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM events WHERE run=?", (key,)).fetchone()[0]
        event = Event(seq=seq,type="run.finished",data={"status":result.status})
        db.execute("INSERT INTO results VALUES (?,?)", (key,json.dumps(data)))
        db.execute("INSERT INTO events VALUES (?,?,?)", (key,seq,event.model_dump_json()))
    return {"status": result.status}


@app.get("/runs/{run_id}/events")
async def events(run_id: UUID, request: Request, after: int = 0,
                 last_event_id: int | None = Header(None)):
    manifest(request, run_id)
    def read(cursor):
        with closing(database(request)) as db:
            rows = db.execute("SELECT seq,body FROM events WHERE run=? AND seq>? ORDER BY seq LIMIT 128",
                              (str(run_id),cursor)).fetchall()
            done = db.execute("SELECT 1 FROM results WHERE run=?", (str(run_id),)).fetchone()
            return rows, done
    async def stream():
        cursor = max(after,last_event_id or 0)
        idle = 0
        while not await request.is_disconnected():
            rows, done = await asyncio.to_thread(read,cursor)
            for cursor, body in rows:
                yield f"id: {cursor}\ndata: {body}\n\n"
            if rows:
                continue
            if done:
                # Recheck after seeing the terminal transaction to avoid missing its last event.
                remaining, _ = await asyncio.to_thread(read,cursor)
                if remaining:
                    continue
                return
            if idle % 20 == 0:
                yield ": keep-alive\n\n"
            idle += 1
            await asyncio.sleep(0.5)
    return StreamingResponse(stream(),media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


site = ROOT / "frontend" / "out"
if site.is_dir():
    app.mount("/", StaticFiles(directory=site, html=True), name="console")

